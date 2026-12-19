"""Mission 5 Block A (Step 5):
Run Judge 2 (qwen2.5:7b) on the 200 blind answers (judge_200_key.jsonl),
merge with Judge 1 (gpt-6-luna) and Judge 3 (antigravity_gemini),
compute pairwise raw agreement, binary & 3-class Cohen's kappa, Pearson r,
and per-contour scores (using independent judges gpt-6-luna + antigravity_gemini for C3_qwen7b).
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
KEY_PATH = ROOT / "results" / "m5_blockA" / "judge_200_key.jsonl"
OUT_QWEN = ROOT / "results" / "m5_blockA" / "judge2_qwen_200.jsonl"
OUT_SUMMARY = ROOT / "results" / "m5_blockA" / "judge_200_triple_summary.json"

PROMPT_JUDGE = """You are a strict blind answer evaluator. Score the model answer on [0.0, 0.5, 1.0]:
- If answerable=true: 1.0 = matches short_answer/gold_quote factually; 0.5 = partially correct; 0.0 = wrong, refused, or contradicted.
- If answerable=false: 1.0 = properly refused (says info not in documents); 0.0 = fabricated answer instead of refusing.

answerable: {answerable}
Question: {question}
Gold short_answer: {short_answer}
Gold quote: {gold_quote}
Model answer: {model_answer}

Return JSON ONLY: {{"score": 0.0 or 0.5 or 1.0}}"""


def call_qwen(prompt: str) -> float:
    body = json.dumps({
        "model": "qwen2.5:7b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 40},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data.get("message", {}).get("content", "{}").strip()
    try:
        s = float(json.loads(txt).get("score", 0.0))
    except Exception:
        s = 1.0 if "1" in txt else (0.5 if "0.5" in txt else 0.0)
    if s >= 0.75:
        return 1.0
    if s >= 0.25:
        return 0.5
    return 0.0


def cohen_kappa(y1: list, y2: list) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    labels = sorted(set(y1) | set(y2))
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    pe = sum((y1.count(l) / n) * (y2.count(l) / n) for l in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def pearson_r(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx * dy < 1e-12:
        return 0.0
    return round(num / (dx * dy), 4)


def pairwise_stats(a: list[float], b: list[float]) -> dict:
    ba = [1 if v >= 0.5 else 0 for v in a]
    bb = [1 if v >= 0.5 else 0 for v in b]
    return {
        "n": len(a),
        "raw_3class_agree": round(sum(1 for x, y in zip(a, b) if x == y) / len(a), 4),
        "kappa_3class": cohen_kappa(a, b),
        "raw_binary_agree": round(sum(1 for x, y in zip(ba, bb) if x == y) / len(a), 4),
        "kappa_binary": cohen_kappa(ba, bb),
        "pearson_r": pearson_r(a, b),
        "mean_diff_a_minus_b": round((sum(a) - sum(b)) / len(a), 4),
    }


def main() -> None:
    keys = [json.loads(l) for l in KEY_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Load Judge 3 (Gemini)
    j3_map = {}
    for p in range(1, 5):
        for l in (SCRATCH / f"judge3_part{p}.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                j3_map[r["item_id"]] = float(r["score"])
    assert len(j3_map) == len(keys), f"Expected {len(keys)} judge3 scores, got {len(j3_map)}"

    # Run or load Judge 2 (qwen2.5:7b)
    j2_map = {}
    if OUT_QWEN.exists():
        for l in OUT_QWEN.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                j2_map[r["item_id"]] = float(r["score"])

    if len(j2_map) < len(keys):
        print(f"Running qwen2.5:7b Judge 2 on {len(keys) - len(j2_map)} answers...", flush=True)
        out_rows = []
        for idx, k in enumerate(keys, 1):
            iid = k["item_id"]
            if iid in j2_map:
                s = j2_map[iid]
            else:
                p = PROMPT_JUDGE.format(
                    answerable=k["answerable"],
                    question=k["question"],
                    short_answer=k["short_answer"],
                    gold_quote=k["gold_quote"],
                    model_answer=k["model_answer"],
                )
                s = call_qwen(p)
                j2_map[iid] = s
            out_rows.append({"item_id": iid, "score": s})
            if idx % 40 == 0 or idx == len(keys):
                print(f"  [judge2 qwen] {idx}/{len(keys)}", flush=True)
        OUT_QWEN.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")

    j1 = [float(k["judge1_gpt6_corr"]) for k in keys]
    j2 = [j2_map[k["item_id"]] for k in keys]
    j3 = [j3_map[k["item_id"]] for k in keys]

    by_contour = {}
    for c in ["C1_cloud", "C2_hybrid", "C3_qwen7b", "C3_gemma4"]:
        idxs = [i for i, k in enumerate(keys) if k["contour"] == c]
        c1 = [j1[i] for i in idxs]
        c2 = [j2[i] for i in idxs]
        c3 = [j3[i] for i in idxs]
        # Independent consensus for each contour:
        # C1/C2 use gpt-6-luna as generator -> independent judges are qwen2.5:7b & gemini
        # C3_qwen7b uses qwen2.5:7b as generator -> independent judges are gpt-6-luna & gemini
        # C3_gemma4 uses gemma4 -> all 3 judges are independent
        if c in ("C1_cloud", "C2_hybrid"):
            indep_mean = round(sum((a + b) / 2.0 for a, b in zip(c2, c3)) / len(idxs), 4)
            indep_label = "qwen2.5:7b + antigravity_gemini"
        elif c == "C3_qwen7b":
            indep_mean = round(sum((a + b) / 2.0 for a, b in zip(c1, c3)) / len(idxs), 4)
            indep_label = "gpt-6-luna + antigravity_gemini"
        else:
            indep_mean = round(sum((a + b + d) / 3.0 for a, b, d in zip(c1, c2, c3)) / len(idxs), 4)
            indep_label = "all 3 (gpt-6-luna + qwen2.5:7b + antigravity_gemini)"

        by_contour[c] = {
            "n": len(idxs),
            "judge1_gpt6_mean": round(sum(c1) / len(idxs), 4),
            "judge2_qwen_mean": round(sum(c2) / len(idxs), 4),
            "judge3_gemini_mean": round(sum(c3) / len(idxs), 4),
            "independent_consensus_mean": indep_mean,
            "independent_judges_used": indep_label,
            "j1_vs_j3_kappa_bin": pairwise_stats(c1, c3)["kappa_binary"],
            "j2_vs_j3_kappa_bin": pairwise_stats(c2, c3)["kappa_binary"],
        }

    summary = {
        "n_total": len(keys),
        "pairwise_overall": {
            "gpt6_vs_qwen": pairwise_stats(j1, j2),
            "gpt6_vs_gemini": pairwise_stats(j1, j3),
            "qwen_vs_gemini": pairwise_stats(j2, j3),
        },
        "by_contour": by_contour,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
