"""Centralized API cost ledger (results/cost_ledger.jsonl) with global $5.00 budget guard (80% = $4.00)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "results" / "cost_ledger.jsonl"
MISSION_BUDGET_USD = 8.48   # $0.48 Mission 1 + $8.00 Mission 2
STOP_THRESHOLD_USD = 6.88   # $0.48 + 80% of $8.00 ($6.40)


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
