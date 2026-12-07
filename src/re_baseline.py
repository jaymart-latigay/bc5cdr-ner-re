"""Co-occurrence baselines for CID relation extraction (ADR-4). No learning."""

from __future__ import annotations

from collections.abc import Sequence

from src.bc5cdr_io import Document
from src.re_data import Candidate
from src.re_eval import Triple, pair_scores


def predict_abstract_cooccurrence(cands: Sequence[Candidate]) -> set[Triple]:
    """Every candidate pair is predicted positive."""
    return {c.triple for c in cands}


def predict_same_sentence(cands: Sequence[Candidate]) -> set[Triple]:
    """Candidates whose two concepts share a sentence are predicted positive."""
    return {c.triple for c in cands if c.same_sentence}


def run_baselines(
    gold_docs: Sequence[Document], cands: Sequence[Candidate]
) -> dict[str, dict]:
    """P/R/F1 of both baselines."""
    return {
        "abstract co-occurrence": pair_scores(
            gold_docs, predict_abstract_cooccurrence(cands)
        ),
        "same-sentence co-occurrence": pair_scores(
            gold_docs, predict_same_sentence(cands)
        ),
    }
