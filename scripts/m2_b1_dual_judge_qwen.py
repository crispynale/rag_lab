"""Mission 2 Block 1.6: Independent Judge #2 (Ollama qwen2.5:7b, different model family) on 150 blinded answers.

Computes:
  - Raw agreement (3-class 0/0.5/1 and binary >=0.5)
  - Cohen's kappa (3-class and binary)
  - Spearman rank correlation
  - Per-contour mean score & bias delta (gpt6_mean - judge2_mean) for C1 Cloud, C2 Hybrid, C3 Local
    to explicitly test whether gpt-6-luna exhibits self-preference bias toward C1/C2 over C3!
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.generation.generators import OllamaGenerator

BLIND_PATH = ROOT / "eval" / "m2_dual_judge_blind_150.jsonl"
KEY_PATH = ROOT / "results" / "m2_block1" / "m2_dual_judge_key_150.jsonl"
OUT_DIR = ROOT / "results" / "m2_block1"


def _extract_json(txt: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", (txt or "").strip(), re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _cohen_kappa(y1: List[str], y2: List[str]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    labels = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def _pearson(x: List[float], y: List[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return round(num / (dx * dy), 4) if dx * dy > 1e-12 else 0.0


def main() -> int:
    blind = [json.loads(ln) for ln in BLIND_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keys = {r["blind_id"]: r for r in (json.loads(ln) for ln in KEY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())}

    scores_cache = OUT_DIR / "m2_dual_judge_qwen_150.jsonl"
    if scores_cache.exists():
        j2_rows = [json.loads(ln) for ln in scores_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        ol = OllamaGenerator(model="qwen2.5:7b")
        sys_p = (
            "You are an independent, strict RAG answer evaluator. Return ONLY valid JSON: "
            '{"correctness": 0.0 | 0.5 | 1.0, "abstained": true | false}\n'
            "Rules:\n"
            "- If answerable=true: correctness=1.0 if the generated answer accurately conveys the reference short_answer, "
            "0.5 if partially correct, 0.0 if wrong or abstained/refused.\n"
            "- If answerable=false: correctness=1.0 if the generated answer refuses/abstains (says documents do not contain the answer), else 0.0."
        )
        j2_rows = []
        print(f"[dual-judge] Scoring {len(blind)} blinded answers with Ollama qwen2.5:7b...", flush=True)
        for idx, it in enumerate(blind, start=1):
            up = (
                f"Answerable: {it['answerable']}\n"
                f"Question: {it['question']}\n"
                f"Reference short_answer: {it['short_answer'] or '(unanswerable — should refuse)'}\n"
                f"Generated answer: {it['generated_answer']}"
            )
            g = ol.generate(sys_p, up, max_tokens=80)
            obj = _extract_json(g["answer"])
            c_raw = float(obj.get("correctness", 0.0) or 0.0)
            # snap to {0.0, 0.5, 1.0}
            c_val = 1.0 if c_raw >= 0.75 else (0.5 if c_raw >= 0.25 else 0.0)
            j2_rows.append({
                "blind_id": it["blind_id"],
                "j2_correctness": c_val,
                "j2_abstained": bool(obj.get("abstained", False)),
            })
            if idx % 30 == 0 or idx == len(blind):
                print(f"  [dual-judge qwen2.5:7b] {idx}/{len(blind)} done", flush=True)
        scores_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in j2_rows) + "\n", encoding="utf-8")

    y1_cls, y2_cls = [], []
    y1_bin, y2_bin = [], []
    y1_num, y2_num = [], []
    ab1, ab2 = [], []
    by_contour: Dict[str, Dict[str, List[float]]] = {}

    for r in j2_rows:
        k = keys[r["blind_id"]]
        c1 = float(k["gpt6_correctness"])
        c2 = float(r["j2_correctness"])
        y1_cls.append(f"{c1:.1f}")
        y2_cls.append(f"{c2:.1f}")
        y1_bin.append("1" if c1 >= 0.5 else "0")
        y2_bin.append("1" if c2 >= 0.5 else "0")
        y1_num.append(c1)
        y2_num.append(c2)
        ab1.append("1" if k["gpt6_abstained"] else "0")
        ab2.append("1" if r["j2_abstained"] else "0")
        cnt = k["contour"]
        by_contour.setdefault(cnt, {"gpt6": [], "j2": []})
        by_contour[cnt]["gpt6"].append(c1)
        by_contour[cnt]["j2"].append(c2)

    n = len(j2_rows)
    out = {
        "n": n,
        "judge1": "openai/gpt-6-luna",
        "judge2": "ollama/qwen2.5:7b",
        "raw_agreement_3class": round(sum(1 for a, b in zip(y1_cls, y2_cls) if a == b) / n, 4),
        "cohen_kappa_3class": _cohen_kappa(y1_cls, y2_cls),
        "raw_agreement_binary": round(sum(1 for a, b in zip(y1_bin, y2_bin) if a == b) / n, 4),
        "cohen_kappa_binary": _cohen_kappa(y1_bin, y2_bin),
        "pearson_r": _pearson(y1_num, y2_num),
        "abstention_agreement": round(sum(1 for a, b in zip(ab1, ab2) if a == b) / n, 4),
        "abstention_kappa": _cohen_kappa(ab1, ab2),
        "by_contour": {
            cnt: {
                "n": len(v["gpt6"]),
                "gpt6_mean": round(sum(v["gpt6"]) / len(v["gpt6"]), 4),
                "judge2_mean": round(sum(v["j2"]) / len(v["j2"]), 4),
                "bias_gpt6_minus_j2": round((sum(v["gpt6"]) - sum(v["j2"])) / len(v["gpt6"]), 4),
            }
            for cnt, v in sorted(by_contour.items())
        },
    }
    (OUT_DIR / "dual_judge_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[dual-judge] SUMMARY:", json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
