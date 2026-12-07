"""Train and evaluate the RE model from the command line (WP5, WP6, WP8).

Usage (from the project root):
    python -m scripts.run_re train        # trains, writes models/re_biomedbert and reports/re_training_history.csv
    python -m scripts.run_re evaluate     # gold-entity and end-to-end evaluation, writes data/predictions/re_* and reports/re_results.json

The notebook ``notebooks/02_re.ipynb`` reads the files these commands produce.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.bc5cdr_io import Document, Relation, load_jsonl, save_jsonl
from src.re_baseline import run_baselines
from src.re_data import generate_all
from src.re_eval import (
    cascade_report,
    gold_triples,
    pair_scores,
    predicted_triples,
    scope_recall,
)
from src.re_model import (
    REDataset,
    load_re_model,
    load_tokenizer,
    pick_device,
    predict_scores,
    train_re,
)

PROCESSED = Path("data/processed")
PREDICTIONS = Path("data/predictions")
REPORTS = Path("reports")


def load_split(split: str) -> list[Document]:
    """Gold documents of one split."""
    return load_jsonl(PROCESSED / f"bc5cdr_{split}.jsonl")


def train() -> None:
    """Train on train, select epoch and threshold on dev."""
    train_docs, dev_docs = load_split("train"), load_split("dev")
    tokenizer = load_tokenizer()
    _, thr, history = train_re(
        generate_all(train_docs), generate_all(dev_docs), dev_docs, tokenizer
    )
    REPORTS.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(REPORTS / "re_training_history.csv", index=False)
    print("best threshold", thr)


def _score(pairs, model, tokenizer, device):
    ds = REDataset(pairs, tokenizer)
    return predict_scores(model, ds, tokenizer, device), ds.lost_marker_rate


def _with_relations(
    docs: list[Document], triples: set[tuple[str, str, str]]
) -> list[Document]:
    """Copies of the documents whose relations are the predicted triples."""
    out = []
    for d in docs:
        rels = [Relation(c, dis) for pmid, c, dis in sorted(triples) if pmid == d.pmid]
        out.append(Document(d.pmid, d.title, d.abstract, list(d.entities), rels))
    return out


def evaluate() -> None:
    """Gold-entity (dev, test) and end-to-end (test) evaluation with the saved model."""
    model, tokenizer, thr = load_re_model()
    device = pick_device()
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    results: dict = {"threshold": thr}

    for split in ("dev", "test"):
        gold = load_split(split)
        pairs = generate_all(gold)
        cands = [c for _, c in pairs]
        scores, lost = _score(pairs, model, tokenizer, device)
        predicted = predicted_triples(cands, scores, thr)
        results[f"gold_{split}"] = {
            "model": pair_scores(gold, predicted),
            "baselines": run_baselines(gold, cands),
            "scope_model": scope_recall(gold, cands, predicted),
            "lost_marker_rate": lost,
        }
        pd.DataFrame(
            {
                "pmid": [c.pmid for c in cands],
                "chemical_id": [c.chemical_id for c in cands],
                "disease_id": [c.disease_id for c in cands],
                "label": [c.label for c in cands],
                "same_sentence": [c.same_sentence for c in cands],
                "score": scores,
            }
        ).to_csv(PREDICTIONS / f"re_scores_gold_{split}.csv", index=False)
        if split == "test":
            save_jsonl(
                _with_relations(gold, predicted),
                "test",
                PREDICTIONS / "re_gold_test.jsonl",
            )
            from src.re_baseline import predict_same_sentence

            results["scope_same_sentence_baseline"] = scope_recall(
                gold, cands, predict_same_sentence(cands)
            )

    # End-to-end: candidates from Partner 1's predicted entities, scored against gold relations.
    gold_test = load_split("test")
    pred_test = load_jsonl(PREDICTIONS / "ner_test.jsonl")
    assert {d.pmid for d in pred_test} == {d.pmid for d in gold_test}, (
        "pmid sets differ"
    )
    pairs = generate_all(pred_test)
    cands = [c for _, c in pairs]
    scores, lost = _score(pairs, model, tokenizer, device)
    predicted = predicted_triples(cands, scores, thr)
    results["e2e_test"] = {
        "model": pair_scores(gold_test, predicted),
        "n_gold": len(gold_triples(gold_test)),
        "n_candidates": len(cands),
        "scope_model": scope_recall(gold_test, cands, predicted),
        "lost_marker_rate": lost,
    }
    cascade_report(gold_test, pred_test, predicted).to_csv(
        REPORTS / "re_cascade_report.csv", index=False
    )
    pd.DataFrame(
        {
            "pmid": [c.pmid for c in cands],
            "chemical_id": [c.chemical_id for c in cands],
            "disease_id": [c.disease_id for c in cands],
            "unused": [c.label for c in cands],
            "same_sentence": [c.same_sentence for c in cands],
            "score": scores,
        }
    ).to_csv(PREDICTIONS / "re_scores_e2e_test.csv", index=False)
    save_jsonl(
        _with_relations(pred_test, predicted), "test", PREDICTIONS / "re_e2e_test.jsonl"
    )

    (REPORTS / "re_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("threshold",)}, indent=2))
    print(
        "gold test  :",
        {
            k: round(v, 3)
            for k, v in results["gold_test"]["model"].items()
            if k in ("precision", "recall", "f1")
        },
    )
    print(
        "e2e test   :",
        {
            k: round(v, 3)
            for k, v in results["e2e_test"]["model"].items()
            if k in ("precision", "recall", "f1")
        },
    )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["train", "evaluate"])
    args = parser.parse_args()
    {"train": train, "evaluate": evaluate}[args.command]()


if __name__ == "__main__":
    main()
