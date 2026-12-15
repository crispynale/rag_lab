"""Chunk-to-evidence matching (by normalized quote & doc_id, NOT by chunk_id)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Tuple

_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize_for_match(text: str) -> str:
    """NFKC -> casefold -> strip punctuation -> collapse whitespace."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).casefold()
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def chunk_matches_evidence(
    chunk: Dict[str, Any],
    evidence: Dict[str, Any],
    word_overlap_threshold: float = 0.80,
) -> bool:
    """Return True if chunk is relevant to evidence item.

    Conditions:
      (a) same doc_id
      (b) normalized quote is substring of normalized chunk text
          OR >= 80% of quote words appear in chunk
      (c) if both have page numbers, allow +-1 page tolerance
    """
    if (chunk.get("doc_id") or "") != (evidence.get("doc_id") or ""):
        return False

    ev_page = evidence.get("page")
    p_start = chunk.get("page_start")
    p_end = chunk.get("page_end")
    if ev_page is not None and p_start is not None and p_end is not None:
        if not (int(p_start) - 1 <= int(ev_page) <= int(p_end) + 1):
            return False

    q_norm = normalize_for_match(evidence.get("quote") or "")
    if not q_norm:
        return False
    c_norm = normalize_for_match(chunk.get("text") or "")
    if not c_norm:
        return False

    if q_norm in c_norm:
        return True

    q_words = q_norm.split()
    if not q_words:
        return False
    c_words = set(c_norm.split())
    matched = sum(1 for w in q_words if w in c_words)
    return (matched / len(q_words)) >= word_overlap_threshold


def compute_evidence_coverage(
    questions: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute fraction of all evidence items present in at least one chunk."""
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for ch in chunks:
        by_doc.setdefault(ch["doc_id"], []).append(ch)

    total_ev = 0
    covered_ev = 0
    missing_examples: List[Dict[str, Any]] = []

    for q in questions:
        if not q.get("answerable", True):
            continue
        for ev in q.get("evidence") or []:
            total_ev += 1
            doc_chunks = by_doc.get(ev.get("doc_id", ""), [])
            if any(chunk_matches_evidence(ch, ev) for ch in doc_chunks):
                covered_ev += 1
            elif len(missing_examples) < 10:
                missing_examples.append(
                    {"q_id": q.get("q_id"), "doc_id": ev.get("doc_id"), "quote": (ev.get("quote") or "")[:120]}
                )

    ratio = (covered_ev / total_ev) if total_ev else 1.0
    return {
        "total_evidence": total_ev,
        "covered_evidence": covered_ev,
        "coverage": round(ratio, 4),
        "missing_examples": missing_examples,
    }
