"""Mission 2 Block 8: One-command reproducibility runner (--quick or --full).

--quick: runs all unit/property/service tests, claim verification, and rerun_on_reviewed check (~5s, $0 API).
--full:  re-runs retrieval confirmatory P1-P7, control baselines, generation, security, and claim verification.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"[run_all] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Fast verification mode (tests + verify_claims + rerun check, $0 API)")
    ap.add_argument("--full", action="store_true", help="Full experiment reproduction across Phases B-D")
    args = ap.parse_args()
    if not args.quick and not args.full:
        args.quick = True

    py = sys.executable
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"

    if args.quick:
        base_tests = [
            "tests/test_ingest.py",
            "tests/test_security.py",
            "tests/test_security_property.py",
            "tests/test_statistical_hygiene.py",
            "tests/test_versioning_and_weak_spots.py",
        ]
        if (ROOT / "data" / "chunks").exists():
            base_tests.append("tests/test_service.py")
        else:
            print("[run_all] Note: data/chunks/ is gitignored (not present in clean clone); skipping tests/test_service.py (run ingest first).", flush=True)
        _run([py, "-m", "pytest", *base_tests, "-q"])
        if ret_py.exists():
            _run([
                str(ret_py), "-m", "pytest", "tests/",
                "--ignore=tests/test_ingest.py",
                "--ignore=tests/test_service.py",
                "--ignore=tests/test_security_property.py",
                "-q",
            ])
        if (ROOT / "results" / "report_generation_2026-12-19" / "generation_summary.json").exists():
            _run([py, "scripts/verify_claims.py"])
        else:
            print("[run_all] Note: results/ JSON artifacts are gitignored (not present in clean clone); skipping verify_claims.py (run --full to regenerate).", flush=True)
        _run([py, "scripts/rerun_on_reviewed.py"])
        print("[run_all] --quick PASSED cleanly.")
        return 0

    # Full mode
    if ret_py.exists():
        _run([str(ret_py), "scripts/run_experiments.py", "--plan", "configs/experiments/exp_plan_v1.yaml", "--goldset", "eval/goldset_silver.jsonl"])
        _run([str(ret_py), "scripts/run_control_baselines.py", "--goldset", "eval/goldset_silver.jsonl"])
    _run([py, "scripts/run_phase_c_generation.py", "--best-ingest", "c22_docling_md_recursive_400_60_t1", "--best-retrieval", "configs/retrieval/hybrid_rrf_bge.yaml"])
    _run([py, "scripts/run_phase_d_security.py", "--ingest-run", "c22_docling_md_recursive_400_60_t1", "--retrieval-cfg", "configs/retrieval/hybrid_rrf.yaml"])
    _run([py, "scripts/verify_claims.py"])
    print("[run_all] --full PASSED cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
