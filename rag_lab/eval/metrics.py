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
    alt_evidences = question.get("alt_evidence") or []
    strict_doc_ids = {e.get("doc_id") for e in evidences if e.get("doc_id")}
    ev_doc_ids = set(strict_doc_ids) | {e.get("doc_id") for e in alt_evidences if e.get("doc_id")}
    pair_doc = question.get("pair_doc_id")
    if pair_doc:
        ev_doc_ids.add(pair_doc)

    # Compute BOTH:
    #  - primary (main): chunk matches primary evidence OR any alt_evidence
    #  - strict: chunk matches ONLY primary evidence (ignores alt_evidence and pair_doc_id)
    rels_main: List[int] = []
    rels_strict: List[int] = []
    ev_first_rank_strict: List[int | None] = [None] * len(evidences)
    alt_first_rank: int | None = None

    for rank, hit in enumerate(retrieved_hits, start=1):
        ch = chunk_by_id.get(hit["chunk_id"])
        matched_primary = False
        matched_alt = False
        if ch is not None:
            for e_idx, ev in enumerate(evidences):
                if chunk_matches_evidence(ch, ev):
                    matched_primary = True
                    if ev_first_rank_strict[e_idx] is None:
                        ev_first_rank_strict[e_idx] = rank
            for aev in alt_evidences:
                if chunk_matches_evidence(ch, aev):
                    matched_alt = True
                    if alt_first_rank is None:
                        alt_first_rank = rank
        rels_strict.append(1 if matched_primary else 0)
        rels_main.append(1 if (matched_primary or matched_alt) else 0)

    out: Dict[str, Any] = {
        "q_id": question.get("q_id"),
        "answerable": True,
        "language": question.get("language", ""),
        "question_type": question.get("question_type", ""),
        "doc_id": evidences[0].get("doc_id", "") if evidences else "",
        "pair_doc_id": pair_doc,
        "top1_score": top1_score,
        "n_evidences": len(evidences),
        "n_alt_evidences": len(alt_evidences),
    }

    for k in K_VALUES:
        if evidences:
            found_strict = sum(1 for r in ev_first_rank_strict if r is not None and r <= k)
            out[f"strict_recall@{k}"] = found_strict / len(evidences)
            out[f"strict_all_ev_recall@{k}"] = 1.0 if found_strict == len(evidences) else 0.0

            # Primary recall: if alt_evidence matched <= k, satisfies single-evidence or adds credit capped at len(evidences)
            alt_hit = 1 if (alt_first_rank is not None and alt_first_rank <= k) else 0
            found_main = min(len(evidences), max(found_strict, alt_hit if len(evidences) == 1 else found_strict + alt_hit))
            out[f"recall@{k}"] = found_main / len(evidences)
            out[f"all_ev_recall@{k}"] = 1.0 if found_main == len(evidences) else 0.0
        else:
            out[f"strict_recall@{k}"] = 0.0
            out[f"strict_all_ev_recall@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
            out[f"all_ev_recall@{k}"] = 0.0

        top_docs = {h["doc_id"] for h in retrieved_hits[:k]}
        out[f"doc_recall@{k}"] = 1.0 if (ev_doc_ids and bool(top_docs & ev_doc_ids)) else 0.0
        out[f"strict_doc_recall@{k}"] = 1.0 if (strict_doc_ids and bool(top_docs & strict_doc_ids)) else 0.0

    first_rel_main = next((i + 1 for i, r in enumerate(rels_main[:10]) if r == 1), None)
    first_rel_strict = next((i + 1 for i, r in enumerate(rels_strict[:10]) if r == 1), None)
    out["mrr@10"] = (1.0 / first_rel_main) if first_rel_main is not None else 0.0
    out["strict_mrr@10"] = (1.0 / first_rel_strict) if first_rel_strict is not None else 0.0

    total_rel = max(1, len(evidences))
    out["ndcg@10"] = ndcg_at_k(rels_main, total_relevant=total_rel, k=10)
    out["strict_ndcg@10"] = ndcg_at_k(rels_strict, total_relevant=total_rel, k=10)
    return out


def _binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_c = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(_binom_pmf(i, n, p) for i in range(k + 1)))


def _binom_sf_ge(k: int, n: int, p: float) -> float:
    """Exact P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(_binom_pmf(i, n, p) for i in range(k, n + 1)))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    """Exact Clopper-Pearson (1-alpha) binomial confidence interval for k/n."""
    if n <= 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "k": 0, "method": "clopper_pearson"}
    k = max(0, min(int(k), int(n)))
    p_hat = k / n
    half = alpha / 2.0

    if k == 0:
        lo = 0.0
    elif k == n:
        lo = half ** (1.0 / n)
    else:
        a, b = 0.0, p_hat
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_sf_ge(k, n, mid) > half:
                b = mid
            else:
                a = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    elif k == 0:
        hi = 1.0 - (half ** (1.0 / n))
    else:
        a, b = p_hat, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if _binom_cdf(k, n, mid) > half:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)

    return {
        "mean": round(p_hat, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n": int(n),
        "k": int(k),
        "method": "clopper_pearson",
    }


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    """Wilson score (1-alpha) confidence interval for k/n."""
    if n <= 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "k": 0, "method": "wilson"}
    k = max(0, min(int(k), int(n)))
    p_hat = k / n
    z = statistics.NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    return {
        "mean": round(p_hat, 4),
        "ci_low": round(max(0.0, center - margin), 4),
        "ci_high": round(min(1.0, center + margin), 4),
        "n": int(n),
        "k": int(k),
        "method": "wilson",
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni multiple-testing correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 4)
    return adjusted


def _is_binary_proportion(values: Sequence[float]) -> bool:
    if not values:
        return False
    return all(abs(float(v)) < 1e-9 or abs(float(v) - 1.0) < 1e-9 for v in values)


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute mean and (1-alpha) CI. Uses exact Clopper-Pearson for binary proportions {0, 1}."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    if _is_binary_proportion(values):
        k = sum(1 for v in values if float(v) >= 0.5)
        cp = clopper_pearson_ci(k, len(values), alpha=alpha)
        return {"mean": cp["mean"], "ci_low": cp["ci_low"], "ci_high": cp["ci_high"]}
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


def _normalize_qid(qid: Any) -> str:
    return str(qid).strip()


def compare_runs(
    run_a_per_q: List[Dict[str, Any]],
    run_b_per_q: List[Dict[str, Any]],
    metric: str = "mrr@10",
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap difference (B - A) on common answerable q_ids (normalized to str)."""
    map_a = {
        _normalize_qid(r["q_id"]): float(r[metric])
        for r in run_a_per_q
        if r.get("answerable", True) and metric in r and r.get("q_id") is not None
    }
    map_b = {
        _normalize_qid(r["q_id"]): float(r[metric])
        for r in run_b_per_q
        if r.get("answerable", True) and metric in r and r.get("q_id") is not None
    }
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return {"n": 0, "n_a": len(map_a), "n_b": len(map_b), "diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}

    diffs = [map_b[q] - map_a[q] for q in common]
    # Use percentile bootstrap directly on diffs (diffs are in [-1, 1], not binary proportions)
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    means = []
    le_zero = 0
    ge_zero = 0
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
        if s <= 0:
            le_zero += 1
        if s >= 0:
            ge_zero += 1
    means.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    p_val = min(1.0, 2.0 * min(le_zero, ge_zero) / n_boot)
    return {
        "n": n,
        "n_a": len(map_a),
        "n_b": len(map_b),
        "diff_mean": round(mean_diff, 4),
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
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
    overall_strict = {
        m: bootstrap_ci([r.get(f"strict_{m}", r[m]) for r in ans], n_boot=n_boot, seed=seed)
        for m in metric_names
    }

    # Cross-lingual breakdown: "pair" (primary: accepts alt_evidence & pair_doc_id) vs "source_only" (strict)
    cl_qs = [r for r in ans if r.get("question_type") == "cross_lingual"]
    if cl_qs:
        cross_lingual_modes = {
            "n": len(cl_qs),
            "pair": {
                "recall@5": round(sum(x["recall@5"] for x in cl_qs) / len(cl_qs), 4),
                "recall@10": round(sum(x["recall@10"] for x in cl_qs) / len(cl_qs), 4),
                "doc_recall@5": round(sum(x["doc_recall@5"] for x in cl_qs) / len(cl_qs), 4),
                "mrr@10": round(sum(x["mrr@10"] for x in cl_qs) / len(cl_qs), 4),
                "ndcg@10": round(sum(x["ndcg@10"] for x in cl_qs) / len(cl_qs), 4),
            },
            "source_only": {
                "recall@5": round(sum(x.get("strict_recall@5", x["recall@5"]) for x in cl_qs) / len(cl_qs), 4),
                "recall@10": round(sum(x.get("strict_recall@10", x["recall@10"]) for x in cl_qs) / len(cl_qs), 4),
                "doc_recall@5": round(sum(x.get("strict_doc_recall@5", x["doc_recall@5"]) for x in cl_qs) / len(cl_qs), 4),
                "mrr@10": round(sum(x.get("strict_mrr@10", x["mrr@10"]) for x in cl_qs) / len(cl_qs), 4),
                "ndcg@10": round(sum(x.get("strict_ndcg@10", x["ndcg@10"]) for x in cl_qs) / len(cl_qs), 4),
            },
        }
    else:
        cross_lingual_modes = {"n": 0}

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
        "overall_strict": overall_strict,
        "cross_lingual_modes": cross_lingual_modes,
        "by_language": _slice(lambda r: r.get("language")),
        "by_question_type": _slice(lambda r: r.get("question_type")),
        "by_doc_id": _slice(lambda r: r.get("doc_id")),
        "unanswerable_top1_scores": unans_summary,
    }
