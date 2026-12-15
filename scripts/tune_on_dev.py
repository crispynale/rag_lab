"""Tune retrieval hyperparameters (alpha, rrf_k, rerank_top_n) STRICTLY on split=dev.

Refuses to run if:
  - goldset_reviewed.jsonl does not exist (unless --debug on smoke_goldset.jsonl)
  - split != "dev" (any attempt to tune on test/all is rejected unless --debug)
  - split=dev is empty

Saves results to results/tuning_dev/ (or results/tuning_dev_debug/ in --debug mode),
writes selected parameters into `dev_tuned_params` of configs/experiments/exp_plan_v1.yaml
(only in non-debug mode), and outputs a Markdown table with paired bootstrap diff vs default.

Usage:
    # Formal tuning after manual review:
    .venv-retrieval\\Scripts\\python.exe scripts/tune_on_dev.py --goldset eval/goldset_reviewed.jsonl

    # Smoke verification (debug mode, does NOT overwrite exp_plan_v1.yaml):
    .venv-retrieval\\Scripts\\python.exe scripts/tune_on_dev.py --goldset eval/smoke_goldset.jsonl --debug
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.evaluate import assert_all_goldset_docs_present, load_goldset
from rag_lab.eval.metrics import aggregate_metrics, compare_runs, evaluate_single_question
from rag_lab.retrieval.search import RetrievalEngine

DEFAULT_INGEST = "c22_pymupdf_text_recursive_400_60_t0"
DEFAULT_PLAN = ROOT / "configs" / "experiments" / "exp_plan_v1.yaml"


def _eval_config(
    engine: RetrievalEngine,
    questions: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    chunk_by_id = {c["chunk_id"]: c for c in engine.chunks}
    per_q = []
    for q in questions:
        hits, _ = engine.search(q["question"], top_k=20)
        per_q.append(evaluate_single_question(q, hits, chunk_by_id))
    agg = aggregate_metrics(per_q, n_boot=1000, seed=seed)
    return agg, per_q


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune alpha, rrf_k, rerank_top_n strictly on split=dev")
    parser.add_argument("--goldset", type=Path, default=ROOT / "eval" / "goldset_reviewed.jsonl")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--ingest-run", default=DEFAULT_INGEST)
    parser.add_argument("--split", default="dev", help="Must be 'dev' (refuses test/all in normal mode)")
    parser.add_argument("--metric", default="mrr@10", choices=["recall@5", "mrr@10", "ndcg@10"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="Debug verification on smoke_goldset (no plan overwrite)")
    args = parser.parse_args()

    gpath = args.goldset if args.goldset.is_absolute() else (ROOT / args.goldset)
    plan_path = args.plan if args.plan.is_absolute() else (ROOT / args.plan)

    if not args.debug:
        if args.split != "dev":
            print(f"ERROR: Refusing to tune on split='{args.split}'. Hyperparameter tuning is allowed ONLY on split='dev'.", file=sys.stderr)
            return 2
        if not gpath.exists():
            print(f"ERROR: Reviewed goldset not found: {gpath}. Complete manual review and export first.", file=sys.stderr)
            return 3
        if "draft" in gpath.name.lower() or "smoke" in gpath.name.lower():
            print(f"ERROR: Refusing to tune formally on non-reviewed file: {gpath}. Use --debug for smoke verification.", file=sys.stderr)
            return 4
        eff_split = "dev"
    else:
        if not gpath.exists():
            print(f"ERROR: Goldset not found: {gpath}", file=sys.stderr)
            return 3
        eff_split = "all"

    questions, full_sha, _, label = load_goldset(goldset_path=gpath, split=eff_split)
    if not questions:
        print(f"ERROR: Split '{eff_split}' in {gpath} is empty (0 questions). Aborting.", file=sys.stderr)
        return 5

    out_dir = ROOT / "results" / ("tuning_dev_debug" if args.debug else "tuning_dev")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load base retrieval configs
    base_weighted = yaml.safe_load((ROOT / "configs" / "retrieval" / "hybrid_weighted.yaml").read_text(encoding="utf-8"))
    base_rrf = yaml.safe_load((ROOT / "configs" / "retrieval" / "hybrid_rrf.yaml").read_text(encoding="utf-8"))
    base_bge = yaml.safe_load((ROOT / "configs" / "retrieval" / "hybrid_rrf_bge.yaml").read_text(encoding="utf-8"))

    # Quick doc_id guard using base engine
    check_engine = RetrievalEngine(args.ingest_run, base_rrf)
    assert_all_goldset_docs_present(questions, check_engine.chunks, args.ingest_run)

    # Grid definitions
    alphas = [0.3, 0.5, 0.7, 0.9]
    rrf_ks = [20, 60, 100]
    rerank_ns = [20, 30, 50] if not args.debug else [20, 30]

    records: List[Dict[str, Any]] = []
    per_q_map: Dict[str, List[Dict[str, Any]]] = {}

    def _run_one(group: str, param_name: str, val: Any, cfg_dict: Dict[str, Any]) -> None:
        eng = RetrievalEngine(args.ingest_run, cfg_dict)
        agg, pq = _eval_config(eng, questions, seed=args.seed)
        ov = agg["overall"]
        key = f"{group}:{param_name}={val}"
        per_q_map[key] = pq
        records.append({
            "key": key,
            "group": group,
            "param": param_name,
            "value": val,
            "recall@5": ov["recall@5"]["mean"],
            "recall@10": ov["recall@10"]["mean"],
            "mrr@10": ov["mrr@10"]["mean"],
            "ndcg@10": ov["ndcg@10"]["mean"],
        })
        print(f"  [{key}] R@5={ov['recall@5']['mean']:.3f} MRR@10={ov['mrr@10']['mean']:.3f} nDCG@10={ov['ndcg@10']['mean']:.3f}", flush=True)

    print(f"Tuning on {gpath.name} (split={eff_split}, n={len(questions)}, debug={args.debug})...", flush=True)

    # 1. alpha for hybrid_weighted (default 0.7)
    for a in alphas:
        c = json.loads(json.dumps(base_weighted))
        c["alpha"] = a
        _run_one("hybrid_weighted", "alpha", a, c)

    # 2. rrf_k for hybrid_rrf (default 60)
    for k in rrf_ks:
        c = json.loads(json.dumps(base_rrf))
        c["rrf_k"] = k
        _run_one("hybrid_rrf", "rrf_k", k, c)

    # 3. rerank_top_n for hybrid_rrf_bge (default 30)
    for n in rerank_ns:
        c = json.loads(json.dumps(base_bge))
        c["rerank_top_n"] = n
        _run_one("hybrid_rrf_bge", "rerank_top_n", n, c)

    def _pick_best(group: str, default_val: Any) -> Tuple[Any, Dict[str, Any]]:
        sub = [r for r in records if r["group"] == group]
        best = max(sub, key=lambda r: (r[args.metric], r["recall@5"], r["ndcg@10"]))
        def_rec = next(r for r in sub if r["value"] == default_val)
        cmp = compare_runs(per_q_map[def_rec["key"]], per_q_map[best["key"]], metric=args.metric, n_boot=1000, seed=args.seed)
        return best["value"], {
            "default": default_val,
            "best": best["value"],
            "metric": args.metric,
            "default_score": def_rec[args.metric],
            "best_score": best[args.metric],
            "diff_mean": cmp["diff_mean"],
            "ci_low": cmp["ci_low"],
            "ci_high": cmp["ci_high"],
            "p_value": cmp["p_value"],
        }

    best_alpha, cmp_alpha = _pick_best("hybrid_weighted", 0.7)
    best_k, cmp_k = _pick_best("hybrid_rrf", 60)
    best_n, cmp_n = _pick_best("hybrid_rrf_bge", 30)

    tuned_block = {
        "tuned_on_split": eff_split,
        "goldset_sha256": full_sha,
        "tuned_date": date.today().isoformat(),
        "selection_metric": args.metric,
        "hybrid_weighted_alpha_dense": best_alpha,
        "rrf_k": best_k,
        "rerank_top_n": best_n,
    }

    summary = {
        "debug": args.debug,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "goldset": str(gpath),
        "split": eff_split,
        "n_questions": len(questions),
        "tuned_params": tuned_block,
        "comparisons_vs_default": {"alpha": cmp_alpha, "rrf_k": cmp_k, "rerank_top_n": cmp_n},
        "all_runs": records,
    }
    (out_dir / "tuning_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Markdown report
    md = [
        f"# Dev Hyperparameter Tuning {'[DEBUG / SMOKE]' if args.debug else '(split=dev)'}",
        "",
        f"- **Goldset:** `{gpath.name}` (`sha256={full_sha[:16]}...`, split=`{eff_split}`, n={len(questions)})",
        f"- **Критерий выбора:** `{args.metric}`",
        "",
        "## Таблица перебора",
        "",
        "| Группа | Параметр | Значение | R@5 | R@10 | MRR@10 | nDCG@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ] + [
        f"| `{r['group']}` | `{r['param']}` | `{r['value']}` | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['mrr@10']:.3f} | {r['ndcg@10']:.3f} |"
        for r in records
    ] + [
        "",
        "## Выбранные значения и парный bootstrap vs default",
        "",
        "| Параметр | Default | Best | Δ (best − def) | 95% CI | p-value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pname, c in [("alpha", cmp_alpha), ("rrf_k", cmp_k), ("rerank_top_n", cmp_n)]:
        md.append(
            f"| `{pname}` | `{c['default']}` ({c['default_score']:.3f}) | `{c['best']}` ({c['best_score']:.3f}) | "
            f"{c['diff_mean']:+.4f} | [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {c['p_value']:.4f} |"
        )
    (out_dir / "tuning_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if not args.debug and plan_path.exists():
        plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
        plan["dev_tuned_params"] = tuned_block
        plan_path.write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"Updated dev_tuned_params in {plan_path}")
    else:
        print(f"[debug] Skipped overwriting {plan_path}; results saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
