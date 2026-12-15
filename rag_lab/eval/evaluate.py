"""End-to-end retrieval evaluator with trace logging and experiment_log.md updates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from rag_lab.eval.matching import compute_evidence_coverage
from rag_lab.eval.metrics import aggregate_metrics, evaluate_single_question
from rag_lab.retrieval.search import RetrievalEngine

ROOT = Path(__file__).resolve().parent.parent.parent


def load_goldset(
    goldset_path: Optional[Path] = None,
    allow_draft: bool = False,
) -> tuple[List[Dict[str, Any]], str, str]:
    """Load goldset JSONL. Returns (questions, goldset_hash, status_label)."""
    if goldset_path is not None:
        path = goldset_path if goldset_path.is_absolute() else (ROOT / goldset_path)
        label = "smoke/debug" if "smoke" in path.name else ("preliminary (draft)" if "draft" in path.name else "custom")
        filter_reviewed = False
    elif allow_draft:
        path = ROOT / "eval" / "goldset_draft.jsonl"
        label = "preliminary (draft)"
        filter_reviewed = False
    else:
        path = ROOT / "eval" / "goldset_reviewed.jsonl"
        label = "reviewed"
        filter_reviewed = True

    if not path.exists():
        raise FileNotFoundError(f"Goldset file not found: {path}")

    raw_bytes = path.read_bytes()
    g_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]

    questions = []
    for ln in raw_bytes.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if filter_reviewed and rec.get("review_status") not in ("accepted", "edited"):
            continue
        questions.append(rec)

    return questions, g_hash, label


def append_experiment_log(
    exp_id: str,
    ingest_run_id: str,
    retrieval_name: str,
    cfg_hash: str,
    goldset_hash: str,
    goldset_label: str,
    summary_metrics: Dict[str, Any],
    evidence_cov: float,
) -> None:
    log_path = ROOT / "docs" / "experiment_log.md"
    if not log_path.exists():
        return
    ov = summary_metrics["overall"]
    metrics_str = (
        f"R@5={ov['recall@5']['mean']:.3f}, R@10={ov['recall@10']['mean']:.3f}, "
        f"MRR@10={ov['mrr@10']['mean']:.3f}, nDCG@10={ov['ndcg@10']['mean']:.3f}, "
        f"cov={evidence_cov:.3f}"
    )
    row = (
        f"| `{exp_id}` | {date.today().isoformat()} | `{ingest_run_id}` × `{retrieval_name}` ({goldset_label}) | "
        f"cfg=`{cfg_hash}`, gold=`{goldset_hash}` | {metrics_str} | auto-logged |\n"
    )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(row)


def run_evaluation(
    exp_id: str,
    ingest_run_id: str,
    retrieval_cfg_path: Path,
    goldset_path: Optional[Path] = None,
    allow_draft: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
    log_to_experiment_md: bool = True,
) -> Dict[str, Any]:
    rcfg = yaml.safe_load(retrieval_cfg_path.read_text(encoding="utf-8"))
    ret_name = rcfg.get("name", retrieval_cfg_path.stem)

    questions, g_hash, g_label = load_goldset(goldset_path=goldset_path, allow_draft=allow_draft)
    engine = RetrievalEngine(ingest_run_id, rcfg)
    chunk_by_id = {c["chunk_id"]: c for c in engine.chunks}

    out_dir = ROOT / "results" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_file = out_dir / "traces.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    cov = compute_evidence_coverage(questions, engine.chunks)

    per_q: List[Dict[str, Any]] = []
    stage_sums: Dict[str, float] = {}
    max_vram_mb = engine.dense.peak_vram_mb if engine.dense else 0.0

    for q in questions:
        hits, trace = engine.search(q["question"], top_k=20, trace_file=trace_file)
        for k, v in trace["timings_ms"].items():
            stage_sums[k] = stage_sums.get(k, 0.0) + float(v)
        max_vram_mb = max(max_vram_mb, float(trace.get("peak_vram_mb", 0.0)))
        per_q.append(evaluate_single_question(q, hits, chunk_by_id))

    n_q = max(1, len(questions))
    avg_timings = {k: round(v / n_q, 3) for k, v in stage_sums.items()}
    agg = aggregate_metrics(per_q, n_boot=n_boot, seed=seed)

    result_payload = {
        "exp_id": exp_id,
        "goldset_label": g_label,
        "goldset_hash": g_hash,
        "ingest_run_id": ingest_run_id,
        "retrieval_config": ret_name,
        "config_hash": engine.cfg_hash,
        "device": engine.device,
        "dense_cache_hit": engine.dense.cache_hit if engine.dense else None,
        "dense_build_time_s": engine.dense.build_time_s if engine.dense else None,
        "peak_vram_mb": max_vram_mb,
        "avg_timings_ms": avg_timings,
        "evidence_coverage": cov,
        "metrics": agg,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # per_question.csv
    fieldnames = [
        "q_id", "answerable", "language", "question_type", "doc_id", "top1_score",
        "recall@1", "recall@3", "recall@5", "recall@10", "recall@20",
        "all_ev_recall@5", "all_ev_recall@10", "doc_recall@5", "doc_recall@10",
        "mrr@10", "ndcg@10",
    ]
    with (out_dir / "per_question.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in per_q:
            w.writerow(r)

    # summary.md
    ov = agg["overall"]
    lines = [
        f"# Evaluation Summary: `{exp_id}` ({g_label})",
        "",
        f"- **Ingest:** `{ingest_run_id}` | **Retrieval:** `{ret_name}` (`cfg_hash={engine.cfg_hash}`)",
        f"- **Goldset:** `{g_label}` (`hash={g_hash}`, answerable={agg['n_answerable']}, unanswerable={agg['n_unanswerable']})",
        f"- **Evidence Coverage:** {cov['covered_evidence']}/{cov['total_evidence']} ({cov['coverage']:.1%})",
        f"- **Device:** `{engine.device}` | **Peak VRAM:** {max_vram_mb:.1f} MB | **Avg query timings (ms):** `{avg_timings}`",
        "",
        "## Основные метрики (95% bootstrap CI)",
        "",
        "| Метрика | Mean | CI low | CI high |",
        "|---|---:|---:|---:|",
    ]
    for m in ("recall@1", "recall@3", "recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10", "doc_recall@5", "doc_recall@10"):
        v = ov[m]
        lines.append(f"| `{m}` | {v['mean']:.4f} | {v['ci_low']:.4f} | {v['ci_high']:.4f} |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if log_to_experiment_md:
        append_experiment_log(
            exp_id, ingest_run_id, ret_name, engine.cfg_hash, g_hash, g_label, agg, cov["coverage"]
        )

    print(
        f"[{exp_id}] R@5={ov['recall@5']['mean']:.3f} R@10={ov['recall@10']['mean']:.3f} "
        f"MRR@10={ov['mrr@10']['mean']:.3f} nDCG@10={ov['ndcg@10']['mean']:.3f} "
        f"cov={cov['coverage']:.3f} vram={max_vram_mb:.1f}MB"
    )
    return result_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a retrieval config on a goldset")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--ingest-run", required=True)
    parser.add_argument("--retrieval-config", type=Path, required=True)
    parser.add_argument("--goldset", type=Path, default=None)
    parser.add_argument("--allow-draft", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_evaluation(
        exp_id=args.exp_id,
        ingest_run_id=args.ingest_run,
        retrieval_cfg_path=args.retrieval_config,
        goldset_path=args.goldset,
        allow_draft=args.allow_draft,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
