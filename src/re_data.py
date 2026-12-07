"""Candidate generation for chemical-induced-disease (CID) relation extraction.

One example is a (pmid, chemical MeSH id, disease MeSH id) pair per abstract
(ADR-1). All chemical x disease pairs in an abstract are candidates (ADR-2).

Example:
    >>> mark_text("Aspirin caused ulcers.", [(0, 7)], [(15, 21)])
    '[CHEM] Aspirin [/CHEM] caused [DIS] ulcers [/DIS].'
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

from src.bc5cdr_io import NO_MESH_ID, Document

# ---------------------------------------------------------------------------
# Sentence splitting (same approach as the EDA notebook, section 8.3; ADR-3)
# ---------------------------------------------------------------------------
try:
    import warnings

    # pysbd 0.3.4 triggers harmless SyntaxWarnings on Python >= 3.12; silence them on import.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        import pysbd

    _segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)

    def sentence_spans(text: str) -> list[tuple[int, int]]:
        """(start, end) character spans of sentences, using pysbd."""
        spans = [(s.start, s.end) for s in _segmenter.segment(text)]
        return spans or [(0, len(text))]

    SPLITTER = "pysbd"
except ImportError:
    _SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")

    def sentence_spans(text: str) -> list[tuple[int, int]]:
        """(start, end) character spans of sentences, using a regex."""
        spans, start = [], 0
        for m in _SENT_END.finditer(text):
            spans.append((start, m.start()))
            start = m.end()
        return spans + [(start, len(text))]

    SPLITTER = "regex"


def sentence_index(spans: list[tuple[int, int]], offset: int) -> int:
    """Index of the sentence that contains a character offset."""
    for i, (s, e) in enumerate(spans):
        if s <= offset < e:
            return i
    return len(spans) - 1


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    """One chemical-disease concept pair in one abstract."""

    pmid: str
    chemical_id: str
    disease_id: str
    label: int  # 1 if the pair is in doc.relations, else 0
    same_sentence: bool  # the two concepts share at least one sentence
    chem_spans: tuple[tuple[int, int], ...]  # all mention spans of the chemical id
    dis_spans: tuple[tuple[int, int], ...]  # all mention spans of the disease id

    @property
    def triple(self) -> tuple[str, str, str]:
        """The (pmid, chemical_id, disease_id) key used for scoring."""
        return (self.pmid, self.chemical_id, self.disease_id)


def generate_candidates(doc: Document) -> list[Candidate]:
    """All chemical x disease MeSH-id pairs of one abstract (ADR-2)."""
    chem_mentions: dict[str, set[tuple[int, int]]] = {}
    dis_mentions: dict[str, set[tuple[int, int]]] = {}
    for e in doc.entities:
        target = chem_mentions if e.type == "Chemical" else dis_mentions
        if e.type not in {"Chemical", "Disease"}:
            continue
        for mid in e.mesh_ids:  # composite mentions carry several ids
            if mid != NO_MESH_ID:
                target.setdefault(mid, set()).add((e.start, e.end))

    spans = sentence_spans(doc.text)

    def sentences(mentions: set[tuple[int, int]]) -> set[int]:
        return {sentence_index(spans, s) for s, _ in mentions}

    gold = {(r.chemical_id, r.disease_id) for r in doc.relations}
    out = []
    for c, d in product(sorted(chem_mentions), sorted(dis_mentions)):
        shared = sentences(chem_mentions[c]) & sentences(dis_mentions[d])
        out.append(
            Candidate(
                pmid=doc.pmid,
                chemical_id=c,
                disease_id=d,
                label=int((c, d) in gold),
                same_sentence=bool(shared),
                chem_spans=tuple(sorted(chem_mentions[c])),
                dis_spans=tuple(sorted(dis_mentions[d])),
            )
        )
    return out


def generate_all(docs: list[Document]) -> list[tuple[Document, Candidate]]:
    """Candidates of all documents, each paired with its document."""
    return [(doc, cand) for doc in docs for cand in generate_candidates(doc)]


def mark_text(
    text: str,
    chem_spans: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    dis_spans: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> str:
    """Insert [CHEM]..[/CHEM] and [DIS]..[/DIS] around mentions (ADR-5)."""
    items = [(s, e, "CHEM") for s, e in chem_spans] + [
        (s, e, "DIS") for s, e in dis_spans
    ]
    items.sort(key=lambda x: (x[0], -(x[1] - x[0])))  # by start, longer first
    kept, last_end = [], -1
    for s, e, role in items:  # drop any span that overlaps an already kept one
        if s >= last_end:
            kept.append((s, e, role))
            last_end = e
    out = text
    for s, e, role in reversed(kept):  # right to left so earlier offsets stay valid
        out = out[:s] + f"[{role}] " + out[s:e] + f" [/{role}]" + out[e:]
    return out


def class_balance(cands: list[Candidate]) -> dict:
    """Candidate count, positives, negatives and the negative:positive ratio."""
    pos = sum(c.label for c in cands)
    neg = len(cands) - pos
    return {
        "n": len(cands),
        "pos": pos,
        "neg": neg,
        "neg_per_pos": round(neg / max(pos, 1), 2),
    }
