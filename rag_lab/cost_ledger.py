"""Centralized API cost ledger (results/cost_ledger.jsonl) with Mission 3 $5.00 budget guard (80% = $4.00)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "results" / "cost_ledger.jsonl"
M1_M2_BASELINE_USD = 0.895453  # Cumulative before Mission 3
M3_BUDGET_USD = 5.00
MISSION_BUDGET_USD = round(M1_M2_BASELINE_USD + M3_BUDGET_USD, 2)     # $5.90 total
STOP_THRESHOLD_USD = round(M1_M2_BASELINE_USD + 0.80 * M3_BUDGET_USD, 2)  # $4.90 (80% of M3 $5.00)


def summarize_ledger(path: Path | None = None) -> Dict[str, Any]:
    """Summarize cost_ledger.jsonl distinguishing ledger records vs actual API calls."""
    p = path or LEDGER_PATH
    if not p.exists():
        return {"total_records": 0, "total_api_calls": 0, "total_cost_usd": 0.0, "by_phase": {}}
    records = 0
    calls = 0
    total = 0.0
    by_phase: Dict[str, Dict[str, Any]] = {}
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        records += 1
        c = int(rec.get("api_calls", 0))
        u = float(rec.get("cost_usd", 0.0))
        calls += c
        total += u
        ph = str(rec.get("phase", "unknown"))
        slot = by_phase.setdefault(ph, {"records": 0, "api_calls": 0, "cost_usd": 0.0})
        slot["records"] += 1
        slot["api_calls"] += c
        slot["cost_usd"] = round(slot["cost_usd"] + u, 6)
    return {
        "total_records": records,
        "total_api_calls": calls,
        "total_cost_usd": round(total, 6),
        "by_phase": by_phase,
    }


def get_cumulative_cost_usd() -> float:
    if not LEDGER_PATH.exists():
        return 0.0
    total = 0.0
    for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            total += float(json.loads(ln).get("cost_usd", 0.0))
        except Exception:
            pass
    return round(total, 6)


def assert_budget_available(additional_est_usd: float = 0.0) -> float:
    cur = get_cumulative_cost_usd()
    if cur + additional_est_usd >= STOP_THRESHOLD_USD:
        raise RuntimeError(
            f"Mission API budget guard triggered: cumulative=${cur:.4f} + est=${additional_est_usd:.4f} "
            f">= 80% threshold (${STOP_THRESHOLD_USD:.2f} of ${MISSION_BUDGET_USD:.2f}). Stopping paid requests."
        )
    return cur


def log_api_cost(
    phase: str,
    script: str,
    model: str,
    api_calls: int,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    note: str = "",
) -> Dict[str, Any]:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    prev = get_cumulative_cost_usd()
    cum = round(prev + float(cost_usd), 6)
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "script": script,
        "model": model,
        "api_calls": int(api_calls),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cost_usd": round(float(cost_usd), 6),
        "cumulative_cost_usd": cum,
        "note": note,
    }
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
