"""Unit tests for RE candidates, baselines, scoring and the collate function.

No model is downloaded: the dataset and collate tests use a tiny fake tokenizer.
"""

from typing import ClassVar

import pytest

from src.bc5cdr_io import NO_MESH_ID, Document, Entity, Relation
from src.re_baseline import (
    predict_abstract_cooccurrence,
    predict_same_sentence,
    run_baselines,
)
from src.re_data import class_balance, generate_candidates, mark_text
from src.re_eval import (
    best_threshold,
    cascade_report,
    pair_scores,
    predicted_triples,
    scope_recall,
)

TEXT_A = "Aspirin caused ulcers. Heparin was safe. Fever followed later."


def toy_doc(
    entities, relations, pmid="1", title="Aspirin caused ulcers.", abstract=None
):
    abstract = abstract or "Heparin was safe. Fever followed later."
    return Document(pmid, title, abstract, entities, relations)


def make_doc():
    # text = "Aspirin caused ulcers. Heparin was safe. Fever followed later."
    ents = [
        Entity(0, 7, "Aspirin", "Chemical", ("C1",)),
        Entity(15, 21, "ulcers", "Disease", ("D1",)),
        Entity(23, 30, "Heparin", "Chemical", ("C2",)),
        Entity(41, 46, "Fever", "Disease", ("D2",)),
    ]
    return toy_doc(ents, [Relation("C1", "D1")])


def test_mark_text_inserts_markers():
    out = mark_text("Aspirin caused ulcers.", [(0, 7)], [(15, 21)])
    assert out == "[CHEM] Aspirin [/CHEM] caused [DIS] ulcers [/DIS]."


def test_mark_text_drops_overlap():
    out = mark_text("abcdef", [(0, 4)], [(2, 6)])
    assert out == "[CHEM] abcd [/CHEM]ef"


def test_generate_candidates_product_and_labels():
    doc = make_doc()
    assert doc.text[0:7] == "Aspirin" and doc.text[41:46] == "Fever"
    cands = generate_candidates(doc)
    assert len(cands) == 4
    assert sum(c.label for c in cands) == 1
    assert class_balance(cands) == {"n": 4, "pos": 1, "neg": 3, "neg_per_pos": 3.0}


def test_candidates_skip_missing_ids_and_expand_composites():
    ents = [
        Entity(0, 7, "Aspirin", "Chemical", ("C1",)),
        Entity(8, 14, "caused", "Chemical", (NO_MESH_ID,)),
        Entity(15, 21, "ulcers", "Disease", ("D1", "D2")),
    ]
    cands = generate_candidates(toy_doc(ents, []))
    assert {(c.chemical_id, c.disease_id) for c in cands} == {
        ("C1", "D1"),
        ("C1", "D2"),
    }
    assert all(c.chem_spans == ((0, 7),) for c in cands)


def test_same_sentence_flag():
    cands = {(c.chemical_id, c.disease_id): c for c in generate_candidates(make_doc())}
    assert cands[("C1", "D1")].same_sentence is True
    assert cands[("C1", "D2")].same_sentence is False


def test_pair_scores_and_threshold():
    doc = make_doc()
    cands = generate_candidates(doc)
    gold_idx = next(i for i, c in enumerate(cands) if c.label)
    scores = [0.1] * len(cands)
    scores[gold_idx] = 0.9
    pred = predicted_triples(cands, scores, 0.5)
    sc = pair_scores([doc], pred)
    assert (sc["tp"], sc["fp"], sc["fn"]) == (1, 0, 0)
    thr, best = best_threshold(cands, scores, [doc])
    assert best["f1"] == 1.0 and 0.1 < thr <= 0.9
    # a prediction for an unknown pmid is ignored
    assert pair_scores([doc], pred | {("999", "C1", "D1")})["fp"] == 0


def test_baselines():
    doc = make_doc()
    cands = generate_candidates(doc)
    assert pair_scores([doc], predict_abstract_cooccurrence(cands))["recall"] == 1.0
    same = predict_same_sentence(cands)
    assert all(c.same_sentence for c in cands if c.triple in same)
    assert len(same) < len(cands)
    out = run_baselines([doc], cands)
    assert set(out) == {"abstract co-occurrence", "same-sentence co-occurrence"}


def test_scope_recall_splits_same_and_cross_sentence():
    doc = make_doc()
    doc.relations.append(Relation("C1", "D2"))  # cross-sentence gold pair
    cands = generate_candidates(doc)
    out = scope_recall([doc], cands, predict_same_sentence(cands))
    assert out["same_sentence"]["recall"] == 1.0
    assert out["cross_sentence"]["recall"] == 0.0


def test_cascade_report_categories():
    gold = Document(
        "1",
        "t.",
        "x.",
        [
            Entity(0, 1, "a", "Chemical", ("C1",)),
            Entity(0, 1, "a", "Chemical", ("C2",)),
            Entity(0, 1, "a", "Chemical", ("C3",)),
            Entity(0, 1, "a", "Chemical", ("C4",)),
            Entity(0, 1, "b", "Disease", ("D1",)),
            Entity(0, 1, "b", "Disease", ("D2",)),
            Entity(0, 1, "b", "Disease", ("D3",)),
            Entity(0, 1, "b", "Disease", ("D4",)),
        ],
        [
            Relation("C1", "D1"),  # found
            Relation("C2", "D2"),  # chemical id not predicted
            Relation("C3", "D3"),  # disease id not predicted
            Relation("C4", "D4"),  # classifier misses it
            Relation("C9", "D9"),  # both ids not predicted
        ],
    )
    pred = Document(
        "1",
        "t.",
        "x.",
        [
            Entity(0, 1, "a", "Chemical", ("C1",)),
            Entity(0, 1, "a", "Chemical", ("C3",)),
            Entity(0, 1, "a", "Chemical", ("C4",)),
            Entity(0, 1, "a", "Chemical", ("C7",)),
            Entity(0, 1, "b", "Disease", ("D1",)),
            Entity(0, 1, "b", "Disease", ("D2",)),
            Entity(0, 1, "b", "Disease", ("D4",)),
        ],
        [],
    )
    predicted = {
        ("1", "C1", "D1"),  # found
        ("1", "C1", "D4"),  # wrong pair, both concepts are gold
        ("1", "C7", "D1"),  # C7 is not a gold concept
    }
    df = cascade_report([gold], [pred], predicted)
    cats = set(df["category"])
    assert {
        "found",
        "missed: chemical id not predicted",
        "missed: disease id not predicted",
        "missed: both ids not predicted",
        "missed: classifier",
        "false positive: wrong pair (both concepts gold)",
        "false positive: NER or normalisation concept",
    } == cats
    assert df[df["group"] == "gold"]["count"].sum() == 5


class FakeTokenizer:
    """Maps marker words to ids; everything else to 5."""

    pad_token_id = 0
    _ids: ClassVar[dict[str, int]] = {
        "[CHEM]": 10,
        "[/CHEM]": 11,
        "[DIS]": 12,
        "[/DIS]": 13,
    }

    def convert_tokens_to_ids(self, token):
        return self._ids[token]

    def __call__(self, text, truncation=True, max_length=512):
        ids = [101] + [self._ids.get(w, 5) for w in text.split()] + [102]
        return {"input_ids": ids[:max_length]}


def test_dataset_and_collate_masks():
    torch = pytest.importorskip("torch")
    from src.re_model import REDataset, make_collate

    doc = make_doc()
    cand = next(c for c in generate_candidates(doc) if c.label)
    ds = REDataset([(doc, cand)], FakeTokenizer())
    item = ds[0]
    assert item["chem_pos"] == [1] and item["dis_pos"] == [5]
    batch = make_collate(0)([item])
    assert batch["chem_mask"][0].sum() == 1 and batch["chem_mask"][0, 1] == 1
    assert batch["dis_mask"][0, 5] == 1
    assert batch["labels"].tolist() == [1]
    assert isinstance(batch["input_ids"], torch.Tensor)
    assert ds.lost_marker_rate == 0.0


def test_lost_markers_fall_back_to_cls():
    pytest.importorskip("torch")
    from src.re_model import REDataset

    doc = make_doc()
    cand = next(c for c in generate_candidates(doc) if c.label)
    ds = REDataset(
        [(doc, cand)], FakeTokenizer(), max_length=1
    )  # truncates all markers
    assert ds[0]["chem_pos"] == [0] and ds[0]["dis_pos"] == [0]
    assert ds.lost_marker_rate == 1.0
