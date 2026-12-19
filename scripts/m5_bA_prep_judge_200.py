"""Mission 5 Block A (Step 5 prep):
Sample 200 stratified random answers (50 each from C1 Cloud, C2 Hybrid, C3 Local qwen2.5:7b, C3* Local gemma4:e2b),
shuffled with seed=202605, stripping contour/model names and Judge 1 (gpt-6-luna) scores into 4 blind packets
for Judge 3 (antigravity_gemini) and a key file for Judge 2 (qwen2.5:7b) + agreement computation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
OUT_DIR = ROOT / "results" / "m5_blockA"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)


def main() -> None:
    gold = {
        r["q_id"]: r
        for r in (json.loads(l) for l in (ROOT / "eval" / "goldset_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    sources = [
        ("C1_cloud", ROOT / "results" / "report_generation_2026-12-19" / "test_contour1_cloud_filesearch" / "predictions.jsonl"),
        ("C2_hybrid", ROOT / "results" / "report_generation_2026-12-19" / "test_contour2_hybrid_gpt6luna" / "predictions.jsonl"),
        ("C3_qwen7b", ROOT / "results" / "report_generation_2026-12-19" / "test_contour3_local_qwen2_5_7b" / "predictions.jsonl"),
        ("C3_gemma4", ROOT / "results" / "m2_block4" / "gemma4_e2b_think_off_test.jsonl"),
    ]
    rng = random.Random(202605)
    selected = []
    for contour, fp in sources:
        rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        picked = rng.sample(rows, 50)
        for r in picked:
            qid = r["q_id"]
            g = gold[qid]
            ev = g.get("evidence") or {}
            if isinstance(ev, list):
                ev = ev[0] if ev else {}
            ans_text = r.get("generated_answer") if "generated_answer" in r else r.get("answer", "")
            selected.append({
                "contour": contour,
                "q_id": qid,
                "answerable": bool(g.get("answerable", True)) and g.get("question_type") != "unanswerable",
                "question": g.get("question", ""),
                "short_answer": g.get("short_answer", ""),
                "gold_quote": (ev.get("quote") or "")[:350],
                "model_answer": (ans_text or "")[:900],
                "judge1_gpt6_corr": float(r.get("correctness", 0.0)),
            })

    rng.shuffle(selected)
    key_rows = []
    blind_rows = []
    for idx, item in enumerate(selected, 1):
        item_id = f"J200_{idx:03d}"
        key_rows.append({"item_id": item_id, **item})
        blind_rows.append({
            "item_id": item_id,
            "answerable": item["answerable"],
            "question": item["question"],
            "short_answer": item["short_answer"],
            "gold_quote": item["gold_quote"],
            "model_answer": item["model_answer"],
        })

    (OUT_DIR / "judge_200_key.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in key_rows) + "\n", encoding="utf-8"
    )
    for p in range(4):
        part = blind_rows[p * 50 : (p + 1) * 50]
        (SCRATCH / f"judge200_part{p+1}.json").write_text(
            json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(f"Prepared 200 blind judge items (50 x 4 contours) in 4 parts.")


if __name__ == "__main__":
    main()
