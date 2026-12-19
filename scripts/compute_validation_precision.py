"""Compute precision of automated dual validation against human audit decisions (with 95% Wilson CI).

Usage:
    .venv\\Scripts\\python.exe scripts/compute_validation_precision.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
AUDIT_SAMPLE_PATH = EVAL_DIR / "audit_sample.jsonl"
REVIEW_STATE_PATH = EVAL_DIR / "goldset_review_state.jsonl"
REVIEWED_PATH = EVAL_DIR / "goldset_reviewed.jsonl"
DOC_OUT = ROOT / "docs" / "validation_audit.md"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _load(p: Path) -> List[Dict]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    audit_items = _load(AUDIT_SAMPLE_PATH)
    audit_ids = {r["q_id"] for r in audit_items}
    human = {}
    for src in (REVIEW_STATE_PATH, REVIEWED_PATH):
        for r in _load(src):
            if r.get("q_id") in audit_ids and r.get("review_status") in ("accepted", "edited", "rejected"):
                human[r["q_id"]] = r

    if not human:
        print("No human audit decisions found yet for eval/audit_sample.jsonl. Review items via eval/review/serve.py first.")
        return 0

    n = len(human)
    agreed_strict = sum(1 for r in human.values() if r["review_status"] == "accepted")
    agreed_lenient = sum(1 for r in human.values() if r["review_status"] in ("accepted", "edited"))
    lo_s, hi_s = wilson_ci(agreed_strict, n)
    lo_l, hi_l = wilson_ci(agreed_lenient, n)

    section = (
        f"\n## 5. Результаты ручного аудита (`n={n}` из {len(audit_items)})\n\n"
        f"- **Точное согласие (`accepted` без правок):** {agreed_strict}/{n} = **{agreed_strict/n:.1%}** (95% Wilson CI: [{lo_s:.1%}, {hi_s:.1%}])\n"
        f"- **Согласие с учётом правок (`accepted` + `edited`):** {agreed_lenient}/{n} = **{agreed_lenient/n:.1%}** (95% Wilson CI: [{lo_l:.1%}, {hi_l:.1%}])\n"
        f"- **Отклонено человеком (`rejected`):** {n - agreed_lenient}/{n} ({(n - agreed_lenient)/n:.1%})\n"
    )
    if DOC_OUT.exists():
        base = DOC_OUT.read_text(encoding="utf-8").split("\n## 5. Результаты ручного аудита")[0]
        DOC_OUT.write_text(base + section, encoding="utf-8")
    print(section.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
