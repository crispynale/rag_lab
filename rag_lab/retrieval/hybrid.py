"""Hybrid fusion strategies: RRF (k=60) and Weighted min-max (default alpha=0.7 dense)."""

from __future__ import annotations

from typing import Dict, List, Tuple


def fuse_rrf(
    bm25_hits: List[Tuple[int, float]],
    dense_hits: List[Tuple[int, float]],
    k: int = 60,
    top_k: int = 50,
) -> List[Tuple[int, float, Dict[str, float]]]:
    """Reciprocal Rank Fusion over two ranked lists of (idx, score)."""
    combined: Dict[int, float] = {}
    breakdown: Dict[int, Dict[str, float]] = {}

    for rank, (idx, raw_s) in enumerate(bm25_hits, start=1):
        contrib = 1.0 / (k + rank)
        combined[idx] = combined.get(idx, 0.0) + contrib
        breakdown.setdefault(idx, {})["bm25_raw"] = raw_s
        breakdown[idx]["bm25_rrf"] = contrib

    for rank, (idx, raw_s) in enumerate(dense_hits, start=1):
        contrib = 1.0 / (k + rank)
        combined[idx] = combined.get(idx, 0.0) + contrib
        breakdown.setdefault(idx, {})["dense_raw"] = raw_s
        breakdown[idx]["dense_rrf"] = contrib

    ranked = sorted(combined.items(), key=lambda x: -x[1])[:top_k]
    return [(idx, float(sc), breakdown[idx]) for idx, sc in ranked]


def _minmax(hits: List[Tuple[int, float]]) -> Dict[int, float]:
    if not hits:
        return {}
    vals = [s for _, s in hits]
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return {idx: (1.0 if s > 0 else 0.0) for idx, s in hits}
    return {idx: (s - lo) / (hi - lo) for idx, s in hits}


def fuse_weighted(
    bm25_hits: List[Tuple[int, float]],
    dense_hits: List[Tuple[int, float]],
    alpha: float = 0.7,
    top_k: int = 50,
) -> List[Tuple[int, float, Dict[str, float]]]:
    """Min-max normalized weighted fusion: alpha * dense_norm + (1 - alpha) * bm25_norm."""
    bm_norm = _minmax(bm25_hits)
    dn_norm = _minmax(dense_hits)
    bm_raw = dict(bm25_hits)
    dn_raw = dict(dense_hits)

    all_ids = set(bm_norm.keys()) | set(dn_norm.keys())
    scored: List[Tuple[int, float, Dict[str, float]]] = []
    for idx in all_ids:
        bn = bm_norm.get(idx, 0.0)
        dn = dn_norm.get(idx, 0.0)
        sc = alpha * dn + (1.0 - alpha) * bn
        scored.append(
            (
                idx,
                float(sc),
                {
                    "dense_raw": dn_raw.get(idx, 0.0),
                    "dense_norm": dn,
                    "bm25_raw": bm_raw.get(idx, 0.0),
                    "bm25_norm": bn,
                },
            )
        )
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]
