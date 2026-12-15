"""Run a grid of ingest_runs x retrieval_configs, reusing cached dense embeddings.

Usage:
    .venv-retrieval\\Scripts\\python.exe scripts/run_grid.py --config configs/retrieval_grid_smoke.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.evaluate import run_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description="Run retrieval evaluation grid")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ingest_runs: List[str] = cfg["ingest_runs"]
    retrieval_configs: List[str] = cfg["retrieval_configs"]
    goldset = Path(cfg["goldset"]) if cfg.get("goldset") else None
    allow_draft = bool(cfg.get("allow_draft", False))
    prefix = str(cfg.get("exp_prefix", "grid"))
    seed = int(cfg.get("seed", 42))

    summary_rows: List[Dict[str, Any]] = []
    for ir in ingest_runs:
        for rc in retrieval_configs:
            rc_path = ROOT / rc
            exp_id = f"{prefix}__{ir}__{rc_path.stem}"
            res = run_evaluation(
                exp_id=exp_id,
                ingest_run_id=ir,
                retrieval_cfg_path=rc_path,
                goldset_path=goldset,
                allow_draft=allow_draft,
                seed=seed,
            )
            ov = res["metrics"]["overall"]
            summary_rows.append(
                {
                    "exp_id": exp_id,
                    "ingest_run": ir,
                    "retrieval": res["retrieval_config"],
                    "coverage": res["evidence_coverage"]["coverage"],
                    "recall@1": ov["recall@1"]["mean"],
                    "recall@3": ov["recall@3"]["mean"],
                    "recall@5": ov["recall@5"]["mean"],
                    "recall@10": ov["recall@10"]["mean"],
                    "mrr@10": ov["mrr@10"]["mean"],
                    "ndcg@10": ov["ndcg@10"]["mean"],
                    "doc_recall@5": ov["doc_recall@5"]["mean"],
                    "peak_vram_mb": res["peak_vram_mb"],
                    "avg_timings_ms": res["avg_timings_ms"],
                }
            )

    out_summary = ROOT / "results" / f"{prefix}_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Grid complete ({len(summary_rows)} experiments) -> {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
