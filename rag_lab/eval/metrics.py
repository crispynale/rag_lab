"""IR metrics (Recall@k, all_evidence_recall, MRR@10, nDCG@10, doc_recall) & paired bootstrap CIs."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Dict, List, Sequence, Tuple

from rag_lab.eval.matching import chunk_matches_evidence

K_VALUES = (1, 3, 5, 10, 20)


def dcg_at_k(rels: Sequence[int], k: int) -> float:
    total = 0.0
    for i, r in enumerate(rels[:k], start=1):
        if r:
            total += float(r) / math.log2(i + 1)
    return total


def ndcg_at_k(rels: Sequence[int], total_relevant: int, k: int = 10) -> float:
    if total_relevant <= 0:
        return 0.0
    dcg = dcg_at_k(rels, k)
    ideal_k = min(total_relevant, k)
    idcg = dcg_at_k([1] * ideal_k, k)
    return (dcg / idcg) if idcg > 0 else 0.0


def evaluate_single_question(
    question: Dict[str, Any],
    retrieved_hits: List[Dict[str, Any]],
    chunk_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute per-question metrics for answerable or top-1 score for unanswerable."""
    answerable = bool(question.get("answerable", True))
    top1_score = float(retrieved_hits[0]["score"]) if retrieved_hits else 0.0

    if not answerable:
        return {
            "q_id": question.get("q_id"),
            "answerable": False,
            "language": question.get("language", ""),
            "question_type": question.get("question_type", ""),
            "doc_id": (question.get("source_passage_id") or "").split("__")[0],
            "top1_score": top1_score,
        }

    evidences = question.get("evidence") or []
    ev_doc_ids = {e.get("doc_id") for e in evidences if e.get("doc_id")}
    # Include parallel partner doc_id for cross_lingual doc-level credit if specified
    pair_doc = question.get("pair_doc_id")
    if pair_doc:
        ev_doc_ids.add(pair_doc)

    # For each retrieved rank, check which evidences it matches
    rels_binary: List[int] = []
    ev_first_rank: List[int | None] = [None] * len(evidences)

    for rank, hit in enumerate(retrieved_hits, start=1):
        ch = chunk_by_id.get(hit["chunk_id"])
        matched_any = False
        if ch is not None:
            for e_idx, ev in enumerate(evidences):
                if chunk_matches_evidence(ch, ev):
                    matched_any = True
                    if ev_first_rank[e_idx] is None:
                        ev_first_rank[e_idx] = rank
        rels_binary.append(1 if matched_any else 0)

    out: Dict[str, Any] = {
        "q_id": question.get("q_id"),
        "answerable": True,
        "language": question.get("language", ""),
        "question_type": question.get("question_type", ""),
        "doc_id": evidences[0].get("doc_id", "") if evidences else "",
        "top1_score": top1_score,
        "n_evidences": len(evidences),
    }

    for k in K_VALUES:
        if evidences:
            found_ev = sum(1 for r in ev_first_rank if r is not None and r <= k)
            out[f"recall@{k}"] = found_ev / len(evidences)
            out[f"all_ev_recall@{k}"] = 1.0 if found_ev == len(evidences) else 0.0
        else:
            out[f"recall@{k}"] = 0.0
            out[f"all_ev_recall@{k}"] = 0.0

        top_docs = {h["doc_id"] for h in retrieved_hits[:k]}
        out[f"doc_recall@{k}"] = 1.0 if (ev_doc_ids and bool(top_docs & ev_doc_ids)) else 0.0

    # MRR@10
    first_rel = next((i + 1 for i, r in enumerate(rels_binary[:10]) if r == 1), None)
    out["mrr@10"] = (1.0 / first_rel) if first_rel is not None else 0.0

    # nDCG@10 (binary relevance; ideal relevant count = max(1, len(evidences)))
    out["ndcg@10"] = ndcg_at_k(rels_binary, total_relevant=max(1, len(evidences)), k=10)
    return out


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute mean and (1-alpha) percentile bootstrap CI."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci_low": round(mean_val, 4), "ci_high": round(mean_val, 4)}

    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int((alpha / 2.0) * n_boot)
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
    }


def compare_runs(
    run_a_per_q: List[Dict[str, Any]],
    run_b_per_q: List[Dict[str, Any]],
    metric: str = "mrr@10",
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap difference (B - A) on common answerable q_ids."""
    map_a = {r["q_id"]: float(r[metric]) for r in run_a_per_q if r.get("answerable") and metric in r}
    map_b = {r["q_id"]: float(r[metric]) for r in run_b_per_q if r.get("answerable") and metric in r}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"n": 0, "diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    diffs = [map_b[q] - map_a[q] for q in common]
    ci = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)

    rng = random.Random(seed)
    n = len(diffs)
    le_zero = 0
    ge_zero = 0
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        if s <= 0:
            le_zero += 1
        if s >= 0:
            ge_zero += 1
    p_val = min(1.0, 2.0 * min(le_zero, ge_zero) / n_boot)
    return {
        "n": n,
        "diff_mean": ci["mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "p_value": round(p_val, 4),
    }


def aggregate_metrics(
    per_q: List[Dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    ans = [r for r in per_q if r.get("answerable")]
    unans = [r for r in per_q if not r.get("answerable")]

    metric_names = (
        [f"recall@{k}" for k in K_VALUES]
        + [f"all_ev_recall@{k}" for k in K_VALUES]
        + [f"doc_recall@{k}" for k in K_VALUES]
        + ["mrr@10", "ndcg@10"]
    )
    overall = {m: bootstrap_ci([r[m] for r in ans], n_boot=n_boot, seed=seed) for m in metric_names}

    def _slice(key_fn) -> Dict[str, Dict[str, float]]:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in ans:
            k = key_fn(r)
            if k:
                groups.setdefault(k, []).append(r)
        out = {}
        for g, items in sorted(groups.items()):
            out[g] = {
                "n": len(items),
                "recall@5": round(sum(x["recall@5"] for x in items) / len(items), 4),
                "recall@10": round(sum(x["recall@10"] for x in items) / len(items), 4),
                "mrr@10": round(sum(x["mrr@10"] for x in items) / len(items), 4),
                "ndcg@10": round(sum(x["ndcg@10"] for x in items) / len(items), 4),
            }
        return out

    unans_scores = [float(r["top1_score"]) for r in unans]
    unans_summary = (
        {
            "n": len(unans_scores),
            "min": round(min(unans_scores), 4),
            "median": round(statistics.median(unans_scores), 4),
            "mean": round(statistics.mean(unans_scores), 4),
            "max": round(max(unans_scores), 4),
            "scores": [round(s, 4) for s in unans_scores],
        }
        if unans_scores
        else {"n": 0}
    )

    return {
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "overall": overall,
        "by_language": _slice(lambda r: r.get("language")),
        "by_question_type": _slice(lambda r: r.get("question_type")),
        "by_doc_id": _slice(lambda r: r.get("doc_id")),
        "unanswerable_top1_scores": unans_summary,
    }
