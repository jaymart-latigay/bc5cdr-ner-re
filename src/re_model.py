"""BiomedBERT with entity markers for CID relation extraction (ADR-5 to ADR-8, ADR-11).

The abstract is tokenised with ``[CHEM]..[/CHEM]`` and ``[DIS]..[/DIS]`` markers
around every mention of the two concepts of a candidate pair. The classifier
concatenates the ``[CLS]`` vector with the mean vector at the start markers of
each concept.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.bc5cdr_io import Document
from src.re_data import Candidate, generate_all, mark_text
from src.re_eval import best_threshold

MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
MARKER_TOKENS = ["[CHEM]", "[/CHEM]", "[DIS]", "[/DIS]"]
MAX_LENGTH = 512
SEED = 42
DEFAULT_OUT_DIR = "models/re_biomedbert"

Pair = tuple[Document, Candidate]


def set_seed(seed: int = SEED) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    """cuda, else mps, else cpu (with a warning)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print(
        "WARNING: no GPU found, training on cpu will take hours. Use a small smoke test."
    )
    return torch.device("cpu")


def load_tokenizer(model_name: str = MODEL_NAME):
    """BiomedBERT tokenizer with the four marker tokens added."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKER_TOKENS})
    return tokenizer


class REDataset(Dataset):
    """Tokenised candidate pairs with the marker positions of both concepts."""

    def __init__(self, pairs: Sequence[Pair], tokenizer, max_length: int = MAX_LENGTH):
        chem_id = tokenizer.convert_tokens_to_ids("[CHEM]")
        dis_id = tokenizer.convert_tokens_to_ids("[DIS]")
        self.items: list[dict] = []
        self.n_lost_markers = 0
        for doc, cand in pairs:
            marked = mark_text(doc.text, cand.chem_spans, cand.dis_spans)
            ids = tokenizer(marked, truncation=True, max_length=max_length)["input_ids"]
            chem_pos = [i for i, t in enumerate(ids) if t == chem_id]
            dis_pos = [i for i, t in enumerate(ids) if t == dis_id]
            if not chem_pos or not dis_pos:
                self.n_lost_markers += 1  # truncation (or overlap) removed all markers
            self.items.append(
                {
                    "input_ids": ids,
                    "chem_pos": chem_pos or [0],  # fall back to [CLS]
                    "dis_pos": dis_pos or [0],
                    "label": cand.label,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]

    @property
    def lost_marker_rate(self) -> float:
        """Share of candidates with no marker of at least one concept (ADR-11)."""
        return self.n_lost_markers / max(len(self), 1)


def make_collate(pad_token_id: int) -> Callable[[list[dict]], dict[str, torch.Tensor]]:
    """Collate function that pads a batch and builds the pooling masks."""

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        length = max(len(b["input_ids"]) for b in batch)
        n = len(batch)
        input_ids = torch.full((n, length), pad_token_id, dtype=torch.long)
        attention = torch.zeros((n, length), dtype=torch.long)
        chem_mask = torch.zeros((n, length))
        dis_mask = torch.zeros((n, length))
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            input_ids[i, :k] = torch.tensor(b["input_ids"])
            attention[i, :k] = 1
            chem_mask[i, b["chem_pos"]] = 1.0
            dis_mask[i, b["dis_pos"]] = 1.0
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "chem_mask": chem_mask,
            "dis_mask": dis_mask,
            "labels": labels,
        }

    return collate


class MarkerClassifier(nn.Module):
    """Encoder + linear head over [CLS], mean chemical marker, mean disease marker."""

    def __init__(
        self, vocab_size: int, model_name: str = MODEL_NAME, dropout: float = 0.1
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.encoder.resize_token_embeddings(vocab_size)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(3 * hidden, 2)

    def forward(self, input_ids, attention_mask, chem_mask, dis_mask) -> torch.Tensor:
        """Class logits of shape (batch, 2)."""
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        cls = hidden[:, 0]
        chem = (hidden * chem_mask.unsqueeze(-1)).sum(1) / chem_mask.sum(
            1, keepdim=True
        ).clamp(min=1)
        dis = (hidden * dis_mask.unsqueeze(-1)).sum(1) / dis_mask.sum(
            1, keepdim=True
        ).clamp(min=1)
        return self.head(self.drop(torch.cat([cls, chem, dis], dim=-1)))


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict_scores(
    model: MarkerClassifier,
    dataset: REDataset,
    tokenizer,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Probability of the positive class for every example, in dataset order."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate(tokenizer.pad_token_id),
    )
    out = []
    for batch in loader:
        batch = _to_device(batch, device)
        logits = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["chem_mask"],
            batch["dis_mask"],
        )
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_re(
    train_pairs: Sequence[Pair],
    dev_pairs: Sequence[Pair],
    dev_docs: Sequence[Document],
    tokenizer,
    *,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    out_dir: str = DEFAULT_OUT_DIR,
    max_length: int = MAX_LENGTH,
) -> tuple[MarkerClassifier, float, list[dict]]:
    """Train, pick epoch and threshold on dev (ADR-7, ADR-8), return the best model."""
    set_seed()
    device = pick_device()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = REDataset(train_pairs, tokenizer, max_length)
    dev_ds = REDataset(dev_pairs, tokenizer, max_length)
    print(
        f"lost-marker rate: train {train_ds.lost_marker_rate:.3%}, dev {dev_ds.lost_marker_rate:.3%}"
    )
    dev_cands = [c for _, c in dev_pairs]

    n_pos = sum(it["label"] for it in train_ds.items)
    n_neg = len(train_ds) - n_pos
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, n_neg / max(n_pos, 1)]).to(device)
    )

    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate(tokenizer.pad_token_id),
    )
    model = MarkerClassifier(len(tokenizer)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(warmup_ratio * total), total
    )

    history: list[dict] = []
    best_f1, best_thr = -1.0, 0.5
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(loader, 1):
            batch = _to_device(batch, device)
            logits = model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["chem_mask"],
                batch["dis_mask"],
            )
            loss = loss_fn(logits, batch["labels"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 100 == 0:
                print(
                    f"  epoch {epoch} step {step}/{len(loader)} loss {running / step:.4f}",
                    flush=True,
                )

        scores = predict_scores(model, dev_ds, tokenizer, device)
        thr, sc = best_threshold(dev_cands, scores, dev_docs)
        row = {
            "epoch": epoch,
            "train_loss": running / len(loader),
            "dev_threshold": thr,
            "dev_p": sc["precision"],
            "dev_r": sc["recall"],
            "dev_f1": sc["f1"],
        }
        history.append(row)
        print(row, flush=True)
        if sc["f1"] > best_f1:
            best_f1, best_thr = sc["f1"], thr
            torch.save(model.state_dict(), out / "best.pt")
            tokenizer.save_pretrained(out)
            (out / "threshold.json").write_text(
                json.dumps({"threshold": thr, "dev_f1": sc["f1"], "epoch": epoch})
            )

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    return model, best_thr, history


def load_re_model(
    out_dir: str = DEFAULT_OUT_DIR,
) -> tuple[MarkerClassifier, object, float]:
    """Load the saved best model, its tokenizer and the dev-tuned threshold."""
    out = Path(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(out)
    model = MarkerClassifier(len(tokenizer))
    device = pick_device()
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    model.to(device)
    threshold = json.loads((out / "threshold.json").read_text())["threshold"]
    return model, tokenizer, threshold


__all__ = [
    "MARKER_TOKENS",
    "MODEL_NAME",
    "MarkerClassifier",
    "REDataset",
    "generate_all",
    "load_re_model",
    "load_tokenizer",
    "make_collate",
    "pick_device",
    "predict_scores",
    "set_seed",
    "train_re",
]
