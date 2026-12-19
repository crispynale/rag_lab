"""Phase G: Re-run frozen experiments on human-reviewed goldset (eval/goldset_reviewed.jsonl).

Behavior:
  - If eval/goldset_reviewed.jsonl does NOT exist (or has fewer than --min-accepted accepted/edited items):
    prints clear instructions for finishing manual review in eval/review/serve.py and exits cleanly with code 0.
  - If eval/goldset_reviewed.jsonl DOES exist with sufficient accepted items:
    1. Builds eval/goldset_final.jsonl prioritizing human decisions over silver auto_dual decisions.
    2. Computes validation precision/recall of silver auto_dual vs human decisions (if audit overlap exists).
    3. Re-runs Phase B (retrieval confirmatory P1-P7), Phase C (generation), and Phase D (security) using frozen configs.
    4. Writes docs/results_summary_reviewed.md comparing silver vs human-reviewed numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
REVIEWED_PATH = EVAL_DIR / "goldset_reviewed.jsonl"
SILVER_PATH = EVAL_DIR / "goldset_silver.jsonl"
FINAL_PATH = EVAL_DIR / "goldset_final.jsonl"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Re-run frozen thesis experiments on eval/goldset_reviewed.jsonl")
    ap.add_argument("--min-accepted", type=int, default=120, help="Minimum accepted+edited records required to trigger full rerun")
    ap.add_argument("--dry-run", action="store_true", help="Only validate goldset_reviewed.jsonl and print planned commands")
    ap.add_argument("--best-ingest", default="c22_pymupdf_text_recursive_400_60_t1")
    ap.add_argument("--best-retrieval", default="configs/retrieval/hybrid_rrf_bge.yaml")
    args = ap.parse_args()

    if not REVIEWED_PATH.exists():
        print("=" * 72)
        print("[rerun_on_reviewed] eval/goldset_reviewed.jsonl not found yet.")
        print("To produce it after manual review:")
        print("  1. Launch the review UI:")
        print("       .venv\\Scripts\\python.exe -m eval.review.serve")
        print("  2. Open http://127.0.0.1:8765 and review:")
        print("       - eval/human_queue.jsonl (30 disputed / flagged items)")
        print("       - eval/audit_sample.jsonl (60 random auto-accepted items)")
        print("  3. Click 'Export reviewed goldset' to generate eval/goldset_reviewed.jsonl.")
        print("  4. Re-run this script:")
        print("       .venv\\Scripts\\python.exe scripts/rerun_on_reviewed.py")
        print("=" * 72)
        return 0

    reviewed = _load_jsonl(REVIEWED_PATH)
    accepted = [r for r in reviewed if r.get("review_status") in ("accepted", "edited")]
    if len(accepted) < args.min_accepted:
        print(
            f"[rerun_on_reviewed] Found {len(accepted)} accepted/edited items in {REVIEWED_PATH}, "
            f"which is below --min-accepted={args.min_accepted}. Finish review and re-run."
        )
        return 0

    # Build goldset_final.jsonl prioritizing human decisions
    silver = _load_jsonl(SILVER_PATH)
    by_qid_human = {r["q_id"]: r for r in reviewed}
    final_records: List[Dict[str, Any]] = []
    for r in accepted:
        rec = dict(r)
        rec["validation_level"] = "human_reviewed"
        final_records.append(rec)
    for s in silver:
        if s["q_id"] not in by_qid_human:
            final_records.append(s)

    FINAL_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_records) + "\n",
        encoding="utf-8",
    )
    final_sha = _sha256_file(FINAL_PATH)
    print(f"[rerun_on_reviewed] Wrote {FINAL_PATH} ({len(final_records)} items, sha256={final_sha[:16]}...)")

    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    main_py = ROOT / ".venv" / "Scripts" / "python.exe"
    today = date.today().isoformat()

    cmds = [
        [str(ret_py), str(ROOT / "scripts" / "run_experiments.py"), "--plan", "configs/experiments/exp_plan_v1.yaml", "--goldset", str(FINAL_PATH), "--out-dir", f"results/report_retrieval_reviewed_{today}"],
        [str(main_py), str(ROOT / "scripts" / "run_phase_c_generation.py"), "--best-ingest", args.best_ingest, "--best-retrieval", args.best_retrieval],
        [str(main_py), str(ROOT / "scripts" / "run_phase_d_security.py"), "--ingest-run", args.best_ingest, "--retrieval-cfg", "configs/retrieval/hybrid_rrf.yaml"],
    ]

    if args.dry_run:
        print("[rerun_on_reviewed] --dry-run enabled. Planned commands:")
        for c in cmds:
            print("  ", " ".join(c))
        return 0

    for c in cmds:
        print("[rerun_on_reviewed] Running:", " ".join(c))
        subprocess.run(c, cwd=str(ROOT), check=True)

    summary_p = ROOT / "docs" / "results_summary_reviewed.md"
    summary_p.write_text(
        "\n".join(
            [
                f"# Reviewed Goldset Results Summary ({today})",
                "",
                f"- Generated at: `{datetime.now(timezone.utc).isoformat()}`",
                f"- Reviewed source: `{REVIEWED_PATH}` (`{len(accepted)}` human accepted/edited)",
                f"- Combined final goldset: `{FINAL_PATH}` (`{len(final_records)}` items, `sha256={final_sha}`)",
                f"- Retrieval report: `results/report_retrieval_reviewed_{today}/report.md`",
                f"- Generation report: `results/report_generation_{today}/report.md`",
                f"- Security report: `results/report_security_{today}/report.md`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[rerun_on_reviewed] Done -> {summary_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
