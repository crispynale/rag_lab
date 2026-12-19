"""Single-command experiment runner for exp_plan_v1.yaml.

Usage:
    # Freeze reviewed goldset SHA-256 into plan and run confirmatory experiments:
    .venv-retrieval\\Scripts\\python.exe scripts/run_experiments.py --plan configs/experiments/exp_plan_v1.yaml --goldset eval/goldset_reviewed.jsonl --freeze

    # Run on frozen reviewed goldset:
    .venv-retrieval\\Scripts\\python.exe scripts/run_experiments.py --plan configs/experiments/exp_plan_v1.yaml --goldset eval/goldset_reviewed.jsonl

    # Debug run on smoke_goldset.jsonl (results clearly marked as debug):
    .venv-retrieval\\Scripts\\python.exe scripts/run_experiments.py --plan configs/experiments/exp_plan_v1.yaml --goldset eval/smoke_goldset.jsonl --debug
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_draft_goldset(path: Path) -> bool:
    if "draft" in path.name.lower() or "pilot" in path.name.lower():
        return True
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("validation_level") in ("auto_dual", "human_reviewed"):
            continue
        if rec.get("review_status") == "pending":
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run thesis experiment plan")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--goldset", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true", help="Write goldset SHA-256 into plan YAML")
    parser.add_argument("--debug", action="store_true", help="Debug mode on smoke_goldset (marked debug)")
    parser.add_argument("--include-exploratory", action="store_true", help="Also run full 12x7 exploratory grid")
    args = parser.parse_args()

    plan_path = args.plan if args.plan.is_absolute() else (ROOT / args.plan)
    goldset_path = args.goldset if args.goldset.is_absolute() else (ROOT / args.goldset)
    if not plan_path.exists():
        raise FileNotFoundError(f"Plan not found: {plan_path}")
    if not goldset_path.exists():
        raise FileNotFoundError(f"Goldset not found: {goldset_path}")

    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(goldset_path)

    if not args.debug:
        if _is_draft_goldset(goldset_path):
            print(
                f"ERROR: Refusing to run formal experiment plan on draft/unreviewed goldset: {goldset_path}. "
                "Complete manual review and export eval/goldset_reviewed.jsonl first (or use --debug on smoke_goldset).",
                file=sys.stderr,
            )
            return 2

        frozen_sha = plan.get("goldset_sha256")
        if args.freeze:
            plan["goldset_sha256"] = actual_sha
            plan_path.write_text(yaml.safe_dump(plan, allow_unicode=True, sort_keys=False), encoding="utf-8")
            print(f"Froze goldset_sha256={actual_sha} into {plan_path}")
            frozen_sha = actual_sha

        if not frozen_sha:
            print(
                f"ERROR: Plan {plan_path.name} has no frozen goldset_sha256. "
                "Re-run with --freeze to lock the reviewed goldset hash into the plan.",
                file=sys.stderr,
            )
            return 3
        if frozen_sha != actual_sha:
            print(
                f"ERROR: Goldset SHA-256 mismatch!\n"
                f"  Plan frozen: {frozen_sha}\n"
                f"  Actual file: {actual_sha}\n"
                "Refusing to run. Re-verify the goldset or pass --freeze intentionally.",
                file=sys.stderr,
            )
            return 4

    seed = int(plan.get("seed", 42))
    plan_id = str(plan.get("plan_id", plan_path.stem))
    prefix = f"debug_{plan_id}" if args.debug else plan_id
    out_root = ROOT / "results" / prefix
    out_root.mkdir(parents=True, exist_ok=True)

    # Collect unique (ingest_run, retrieval_config, split) tasks
    unique_tasks: Dict[Tuple[str, str, str], str] = {}
    confirmatory_refs: List[Dict[str, Any]] = []

    for comp in plan.get("confirmatory", []):
        split = "all" if args.debug else str(comp.get("split", "test"))
        runs_meta = []
        for r in comp["runs"]:
            ir = r["ingest_run"]
            rc = r["retrieval_config"]
            key = (ir, rc, split)
            if key not in unique_tasks:
                exp_id = f"{prefix}__{ir}__{Path(rc).stem}__{split}"
                unique_tasks[key] = exp_id
            runs_meta.append({
                "label": r["label"],
                "ingest_run": ir,
                "retrieval_config": rc,
                "split": split,
                "exp_id": unique_tasks[key],
            })
        confirmatory_refs.append({
            "id": comp["id"],
            "title": comp["title"],
            "split": split,
            "runs": runs_meta,
        })

    exploratory_refs: List[Dict[str, Any]] = []
    if args.include_exploratory and plan.get("exploratory"):
        exp_cfg = plan["exploratory"]
        split = "all" if args.debug else str(exp_cfg.get("split", "test"))
        for ir in exp_cfg.get("ingest_runs", []):
            for rc in exp_cfg.get("retrieval_configs", []):
                key = (ir, rc, split)
                if key not in unique_tasks:
                    exp_id = f"{prefix}__{ir}__{Path(rc).stem}__{split}"
                    unique_tasks[key] = exp_id
                exploratory_refs.append({
                    "ingest_run": ir,
                    "retrieval_config": rc,
                    "retrieval_name": Path(rc).stem,
                    "split": split,
                    "exp_id": unique_tasks[key],
                })

    print(f"Running {len(unique_tasks)} unique isolated experiments (debug={args.debug})...", flush=True)
    for (ir, rc, split), exp_id in unique_tasks.items():
        cmd = [
            sys.executable,
            "-m",
            "rag_lab.eval.evaluate",
            "--exp-id",
            exp_id,
            "--ingest-run",
            ir,
            "--retrieval-config",
            str(ROOT / rc),
            "--goldset",
            str(goldset_path),
            "--split",
            split,
            "--seed",
            str(seed),
            "--out-root",
            str(out_root),
        ]
        if args.debug:
            cmd.append("--no-log")
        subprocess.run(cmd, cwd=str(ROOT), check=True)

    manifest = {
        "plan_id": plan_id,
        "debug": args.debug,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "goldset_path": str(goldset_path),
        "goldset_sha256": actual_sha,
        "out_root": str(out_root),
        "center": plan.get("center"),
        "confirmatory": confirmatory_refs,
        "exploratory": exploratory_refs,
    }
    manifest_path = out_root / "plan_results.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved plan manifest -> {manifest_path}")

    # Generate report & plots
    rep_dir = ROOT / "results" / (f"report_debug_{date.today().isoformat()}" if args.debug else f"report_retrieval_{date.today().isoformat()}")
    rep_cmd = [
        sys.executable,
        str(ROOT / "scripts" / "make_report.py"),
        "--manifest",
        str(manifest_path),
        "--out-dir",
        str(rep_dir),
    ]
    if args.debug:
        rep_cmd.append("--debug")
    subprocess.run(rep_cmd, cwd=str(ROOT), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
