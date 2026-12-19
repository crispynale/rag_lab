"""Phase C.7: Compute agreement & Cohen's kappa between LLM judge and human audit on eval/judge_audit.csv."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT_CSV = ROOT / "eval" / "judge_audit.csv"


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return 0.0, 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in set(ca) | set(cb))
    return round(po, 4), round((po - pe) / (1.0 - pe), 4) if abs(1.0 - pe) > 1e-12 else 1.0


def main() -> int:
    if not AUDIT_CSV.exists():
        print(f"Audit CSV not found: {AUDIT_CSV}")
        return 0
    rows = []
    with AUDIT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (r.get("human_correctness") or "").strip():
                rows.append(r)
    if not rows:
        print("No human annotations filled in eval/judge_audit.csv yet.")
        return 0
    jc = [str(float(r["judge_correctness"])) for r in rows]
    hc = [str(float(r["human_correctness"])) for r in rows]
    po_c, k_c = cohen_kappa(jc, hc)
    print(f"Judge vs Human (n={len(rows)}): correctness agreement={po_c:.1%}, Cohen's kappa={k_c:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
