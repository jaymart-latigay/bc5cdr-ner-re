"""Scoring for CID relation extraction (ADR-9, ADR-10).

Scores are micro precision / recall / F1 over (pmid, chemical_id, disease_id)
triples, against the gold relations of the processed files.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.bc5cdr_io import NO_MESH_ID, Document
from src.ner_eval import prf
from src.re_data import Candidate

Triple = tuple[str, str, str]


def gold_triples(docs: Sequence[Document]) -> set[Triple]:
    """All gold (pmid, chemical_id, disease_id) triples."""
    return {(d.pmid, r.chemical_id, r.disease_id) for d in docs for r in d.relations}


def pair_scores(gold_docs: Sequence[Document], predicted: set[Triple]) -> dict:
    """Micro P/R/F1 of predicted triples against the gold relations."""
    gold = gold_triples(gold_docs)
    pmids = {d.pmid for d in gold_docs}
    predicted = {t for t in predicted if t[0] in pmids}
    return prf(len(gold & predicted), len(predicted - gold), len(gold - predicted))


def predicted_triples(
    cands: Sequence[Candidate], scores: Sequence[float], threshold: float
) -> set[Triple]:
    """Triples of candidates whose score reaches the threshold."""
    return {c.triple for c, s in zip(cands, scores, strict=True) if s >= threshold}


def best_threshold(
    cands: Sequence[Candidate],
    scores: Sequence[float],
    gold_docs: Sequence[Document],
    grid: Sequence[float] | None = None,
) -> tuple[float, dict]:
    """Threshold with the highest F1 (ties: the larger threshold) and its scores."""
    grid = grid if grid is not None else [i / 20 for i in range(1, 20)]
    best_t, best = grid[0], None
    for t in grid:
        sc = pair_scores(gold_docs, predicted_triples(cands, scores, t))
        if best is None or sc["f1"] >= best["f1"]:
            best_t, best = t, sc
    return best_t, best


def scope_recall(
    gold_docs: Sequence[Document], cands: Sequence[Candidate], predicted: set[Triple]
) -> dict:
    """Recall of gold triples split by same-sentence vs cross-sentence candidates."""
    same = {c.triple: c.same_sentence for c in cands}
    out = {
        "same_sentence": {"gold": 0, "found": 0},
        "cross_sentence": {"gold": 0, "found": 0},
        "not_a_candidate": 0,
    }
    for t in gold_triples(gold_docs):
        if t not in same:
            out["not_a_candidate"] += 1
            continue
        key = "same_sentence" if same[t] else "cross_sentence"
        out[key]["gold"] += 1
        out[key]["found"] += int(t in predicted)
    for key in ("same_sentence", "cross_sentence"):
        g = out[key]["gold"]
        out[key]["recall"] = out[key]["found"] / g if g else 0.0
    return out


def _concepts(doc: Document) -> dict[str, set[str]]:
    """Real MeSH ids per entity type of one document."""
    out: dict[str, set[str]] = {"Chemical": set(), "Disease": set()}
    for e in doc.entities:
        for mid in e.mesh_ids:
            if mid != NO_MESH_ID and e.type in out:
                out[e.type].add(mid)
    return out


def cascade_report(
    gold_docs: Sequence[Document],
    pred_docs: Sequence[Document],
    predicted: set[Triple],
) -> pd.DataFrame:
    """Why gold relations are missed and why predicted ones are wrong (ADR-10)."""
    gold_c = {d.pmid: _concepts(d) for d in gold_docs}
    pred_c = {d.pmid: _concepts(d) for d in pred_docs}
    empty = {"Chemical": set(), "Disease": set()}
    gold = gold_triples(gold_docs)

    gold_rows: dict[str, int] = {}
    for pmid, c, d in gold:
        if (pmid, c, d) in predicted:
            cat = "found"
        else:
            pc = pred_c.get(pmid, empty)
            miss_c, miss_d = c not in pc["Chemical"], d not in pc["Disease"]
            if miss_c and miss_d:
                cat = "missed: both ids not predicted"
            elif miss_c:
                cat = "missed: chemical id not predicted"
            elif miss_d:
                cat = "missed: disease id not predicted"
            else:
                cat = "missed: classifier"
        gold_rows[cat] = gold_rows.get(cat, 0) + 1

    pred_rows: dict[str, int] = {}
    pmids = {d.pmid for d in gold_docs}
    for pmid, c, d in predicted - gold:
        if pmid not in pmids:
            continue
        gc = gold_c.get(pmid, empty)
        if c in gc["Chemical"] and d in gc["Disease"]:
            cat = "false positive: wrong pair (both concepts gold)"
        else:
            cat = "false positive: NER or normalisation concept"
        pred_rows[cat] = pred_rows.get(cat, 0) + 1

    rows = []
    for group, counts in (("gold", gold_rows), ("predicted", pred_rows)):
        total = sum(counts.values())
        for cat, n in sorted(counts.items()):
            rows.append(
                {"group": group, "category": cat, "count": n, "share": n / total}
            )
    return pd.DataFrame(rows, columns=["group", "category", "count", "share"])
