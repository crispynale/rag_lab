"""Phase B.4 & B.5: Exploratory retrieval improvements STRICTLY on split=dev, post-hoc test of winners & determinism check.

Usage:
    .venv-retrieval\\Scripts\\python.exe scripts/run_dev_improvements.py --goldset eval/goldset_silver.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.evaluate import load_goldset, run_evaluation
from rag_lab.eval.metrics import compare_runs

CENTER_INGEST = "c22_pymupdf_text_recursive_400_60_t0"
CENTER_RET = "configs/retrieval/hybrid_rrf.yaml"


def _ensure_extra_ingest_runs() -> None:
    """Create 3 extra chunk-size / parent_child ingest runs (on pymupdf_text) if not already present."""
    py_ing = ROOT / ".venv" / "Scripts" / "python.exe"
    cfg_dir = ROOT / "configs" / "ingest_dev_exp"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("c22_pymupdf_text_recursive_200_30_t1", "recursive", 200, 30, True),
        ("c22_pymupdf_text_recursive_300_45_t1", "recursive", 300, 45, True),
        ("c22_pymupdf_text_recursive_480_60_t1", "recursive", 480, 60, True),
        ("c22_pymupdf_text_parent_child_150_600_t1", "parent_child", 150, 600, True),
    ]
    for run_id, ctype, sz, ov, prep in specs:
        out_jsonl = ROOT / "data" / "chunks" / run_id / "chunks.jsonl"
        if out_jsonl.exists():
            continue
        chunker = (
            {"type": "parent_child", "child_size": sz, "parent_size": ov, "max_tokens_hard": 480}
            if ctype == "parent_child"
            else {"type": ctype, "chunk_size": sz, "chunk_overlap": ov, "max_tokens_hard": 480}
        )
        cfg = {
            "run_id": run_id,
            "parser": "pymupdf_text",
            "prepend_doc_title": prep,
            "cleaning": {
                "enabled": True,
                "remove_headers_footers": True,
                "header_footer_zone_ratio": 0.12,
                "header_footer_min_page_ratio": 0.40,
                "clean_pua_and_bullets": True,
                "fix_hyphenation": True,
                "normalize_whitespace": True,
                "unicode_nfkc": True,
                "normalize_mixed_script": False,
            },
            "chunker": chunker,
            "doc_filter": {"status": "active"},
        }
        cp = cfg_dir / f"{run_id}.yaml"
        cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"[dev-ingest] Building {run_id}...", flush=True)
        subprocess.run([str(py_ing), "-m", "rag_lab.ingest.run_ingest", "--config", str(cp)], cwd=str(ROOT), check=True)


def _ensure_extra_retrieval_configs() -> None:
    rdir = ROOT / "configs" / "retrieval"
    extras = {
        "hybrid_weighted_bge.yaml": {
            "name": "hybrid_weighted_bge",
            "mode": "hybrid",
            "fusion": "weighted",
            "alpha": 0.7,
            "candidate_k": 50,
            "tokenization": "stem",
            "dense_model": "intfloat/multilingual-e5-small",
            "rerank": "bge_m3",
            "rerank_top_n": 30,
        },
        "hybrid_rrf_e5base.yaml": {
            "name": "hybrid_rrf_e5base",
            "mode": "hybrid",
            "fusion": "rrf",
            "rrf_k": 60,
            "candidate_k": 50,
            "tokenization": "stem",
            "dense_model": "intfloat/multilingual-e5-base",
            "rerank": "none",
        },
        "hybrid_rrf_e5base_bge.yaml": {
            "name": "hybrid_rrf_e5base_bge",
            "mode": "hybrid",
            "fusion": "rrf",
            "rrf_k": 60,
            "candidate_k": 50,
            "tokenization": "stem",
            "dense_model": "intfloat/multilingual-e5-base",
            "rerank": "bge_m3",
            "rerank_top_n": 30,
        },
    }
    for fname, obj in extras.items():
        p = rdir / fname
        if not p.exists():
            p.write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _run_isolated(exp_id: str, ingest_run: str, rc_rel: str, goldset: Path, split: str, out_root: Path, log_md: bool) -> Dict[str, Any]:
    cmd = [
        sys.executable, "-m", "rag_lab.eval.evaluate",
        "--exp-id", exp_id,
        "--ingest-run", ingest_run,
        "--retrieval-config", str(ROOT / rc_rel),
        "--goldset", str(goldset),
        "--split", split,
        "--seed", "42",
        "--out-root", str(out_root),
    ]
    if not log_md:
        cmd.append("--no-log")
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return json.loads((out_root / exp_id / "metrics.json").read_text(encoding="utf-8"))


def _load_pq(out_root: Path, exp_id: str) -> List[Dict[str, Any]]:
    import csv
    rows = []
    with (out_root / exp_id / "per_question.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d = dict(r)
            d["answerable"] = str(r.get("answerable", "")).lower() == "true"
            for k in ("recall@5", "recall@10", "mrr@10", "ndcg@10"):
                if r.get(k) not in (None, ""):
                    d[k] = float(r[k])
            rows.append(d)
    return rows


def _median_latency_ms(out_root: Path, exp_id: str) -> float:
    tp = out_root / exp_id / "traces.jsonl"
    if not tp.exists():
        return 0.0
    lats = []
    for ln in tp.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            tr = json.loads(ln)
            lats.append(sum(float(v) for v in (tr.get("timings_ms") or {}).values()))
    return round(statistics.median(lats), 2) if lats else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Exploratory dev retrieval improvements + post-hoc test & determinism check")
    parser.add_argument("--goldset", type=Path, default=ROOT / "eval" / "goldset_silver.jsonl")
    args = parser.parse_args()

    _ensure_extra_ingest_runs()
    _ensure_extra_retrieval_configs()

    out_root = ROOT / "results" / "dev_improvements"
    out_root.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("center_t0_rrf", CENTER_INGEST, CENTER_RET),
        ("t1_rrf", "c22_pymupdf_text_recursive_400_60_t1", "configs/retrieval/hybrid_rrf.yaml"),
        ("t0_rrf_bge", CENTER_INGEST, "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("t1_rrf_bge", "c22_pymupdf_text_recursive_400_60_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("t1_weighted_bge", "c22_pymupdf_text_recursive_400_60_t1", "configs/retrieval/hybrid_weighted_bge.yaml"),
        ("pymupdf4llm_t1_rrf_bge", "c22_pymupdf4llm_md_recursive_400_60_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("docling_t1_rrf_bge", "c22_docling_md_recursive_400_60_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("chunk200_t1_rrf_bge", "c22_pymupdf_text_recursive_200_30_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("chunk300_t1_rrf_bge", "c22_pymupdf_text_recursive_300_45_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("chunk480_t1_rrf_bge", "c22_pymupdf_text_recursive_480_60_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("parent_child_t1_rrf_bge", "c22_pymupdf_text_parent_child_150_600_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
        ("e5base_t1_rrf", "c22_pymupdf_text_recursive_400_60_t1", "configs/retrieval/hybrid_rrf_e5base.yaml"),
        ("e5base_t1_rrf_bge", "c22_pymupdf_text_recursive_400_60_t1", "configs/retrieval/hybrid_rrf_e5base_bge.yaml"),
    ]

    dev_rows = []
    center_pq = None
    for label, ir, rc in candidates:
        eid = f"dev__{label}"
        m = _run_isolated(eid, ir, rc, args.goldset, split="dev", out_root=out_root, log_md=False)
        med_ms = _median_latency_ms(out_root, eid)
        ov = m["metrics"]["overall"]
        pq = _load_pq(out_root, eid)
        if label == "center_t0_rrf":
            center_pq = pq
        cmp = compare_runs(center_pq, pq, metric="mrr@10", n_boot=1000, seed=42) if center_pq else {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
        beats_ci = bool(cmp["ci_low"] > 0.0)
        dev_rows.append({
            "label": label,
            "ingest_run": ir,
            "retrieval_config": rc,
            "recall@5": ov["recall@5"]["mean"],
            "recall@10": ov["recall@10"]["mean"],
            "mrr@10": ov["mrr@10"]["mean"],
            "ndcg@10": ov["ndcg@10"]["mean"],
            "median_ms": med_ms,
            "vram_mb": m["peak_vram_mb"],
            "diff_mrr_vs_center": cmp["diff_mean"],
            "ci_low": cmp["ci_low"],
            "ci_high": cmp["ci_high"],
            "beats_center_ci": beats_ci,
        })

    # Selection rule (Phase B.5):
    #  - best_fast: highest MRR@10 on dev with median_ms < 1000
    #  - best_quality: highest MRR@10 on dev without latency constraint
    fast_cands = [r for r in dev_rows if r["median_ms"] < 1000.0]
    best_fast = max(fast_cands, key=lambda r: (r["mrr@10"], r["recall@5"])) if fast_cands else max(dev_rows, key=lambda r: r["mrr@10"])
    best_quality = max(dev_rows, key=lambda r: (r["mrr@10"], r["recall@5"]))

    # Evaluate winners on split=test ONCE (tagged post-hoc)
    winners_to_test = {best_fast["label"]: best_fast, best_quality["label"]: best_quality}
    test_results = {}
    for lbl, row in winners_to_test.items():
        eid = f"posthoc_test__{lbl}"
        m = _run_isolated(eid, row["ingest_run"], row["retrieval_config"], args.goldset, split="test", out_root=out_root, log_md=True)
        test_results[lbl] = {
            "exp_id": eid,
            "post_hoc": True,
            "ingest_run": row["ingest_run"],
            "retrieval_config": row["retrieval_config"],
            "median_ms": _median_latency_ms(out_root, eid),
            "vram_mb": m["peak_vram_mb"],
            "overall": m["metrics"]["overall"],
            "overall_strict": m["metrics"].get("overall_strict"),
        }

    # Determinism check: re-run best_fast on split=test and verify identical MRR@10 & Recall@5
    det_eid = f"determinism_check__{best_fast['label']}"
    m_det = _run_isolated(det_eid, best_fast["ingest_run"], best_fast["retrieval_config"], args.goldset, split="test", out_root=out_root, log_md=False)
    r1 = test_results[best_fast["label"]]["overall"]
    r2 = m_det["metrics"]["overall"]
    det_ok = (r1["recall@5"]["mean"] == r2["recall@5"]["mean"]) and (r1["mrr@10"]["mean"] == r2["mrr@10"]["mean"]) and (r1["ndcg@10"]["mean"] == r2["ndcg@10"]["mean"])

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dev_candidates": dev_rows,
        "selected_best_fast": best_fast,
        "selected_best_quality": best_quality,
        "posthoc_test_results": test_results,
        "determinism_check": {
            "config": best_fast["label"],
            "passed": det_ok,
            "run1_mrr10": r1["mrr@10"]["mean"],
            "run2_mrr10": r2["mrr@10"]["mean"],
            "run1_r5": r1["recall@5"]["mean"],
            "run2_r5": r2["recall@5"]["mean"],
        },
    }
    (out_root / "dev_improvements_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Разведочный цикл улучшений поиска (ТОЛЬКО `split=dev`) + post-hoc проверка на `test`",
        "",
        "| Кандидат | Ingest | Retrieval | R@5 (dev) | R@10 (dev) | MRR@10 (dev) | nDCG@10 | Med ms | Δ MRR vs center | >CI? |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ] + [
        f"| `{r['label']}` | `{r['ingest_run']}` | `{Path(r['retrieval_config']).stem}` | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['mrr@10']:.3f} | {r['ndcg@10']:.3f} | {r['median_ms']:.1f} | {r['diff_mrr_vs_center']:+.3f} [{r['ci_low']:+.3f},{r['ci_high']:+.3f}] | {'✅' if r['beats_center_ci'] else '—'} |"
        for r in dev_rows
    ] + [
        "",
        f"- **Лучшая конфигурация (<1 с/запрос):** `{best_fast['label']}` (dev MRR@10={best_fast['mrr@10']:.4f}, median={best_fast['median_ms']:.1f} мс)",
        f"- **Лучшая по качеству без ограничения задержки:** `{best_quality['label']}` (dev MRR@10={best_quality['mrr@10']:.4f}, median={best_quality['median_ms']:.1f} мс)",
        f"- **Проверка детерминизма (`{best_fast['label']}` на test):** `passed={det_ok}` (MRR@10: {r1['mrr@10']['mean']:.4f} vs {r2['mrr@10']['mean']:.4f}, R@5: {r1['recall@5']['mean']:.4f} vs {r2['recall@5']['mean']:.4f})",
    ]
    (out_root / "dev_improvements_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
