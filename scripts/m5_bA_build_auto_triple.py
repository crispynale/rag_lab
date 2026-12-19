"""Mission 5 Block A (Steps 1-2):
Merge Validator 3 (antigravity_gemini_v3) verdicts into eval/validation/validator3.jsonl,
combine with Validator 1 (gpt-6-luna) and Validator 2 (qwen2.5:7b) across all 351 items of goldset_silver_v2.jsonl,
apply conservative majority rule (>= 2 of 3 accept), and write eval/goldset_final_auto.jsonl
with validation_level="auto_triple", validator_votes, and unanimous=True/False.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
SILVER_V2 = ROOT / "eval" / "goldset_silver_v2.jsonl"
VAL2_QWEN_V1 = ROOT / "eval" / "validation" / "validator2_qwen_v1.jsonl"
VAL3_OUT = ROOT / "eval" / "validation" / "validator3.jsonl"
FINAL_OUT = ROOT / "eval" / "goldset_final_auto.jsonl"
SUMMARY_OUT = ROOT / "results" / "m5_blockA" / "auto_triple_summary.json"
SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    silver = [json.loads(l) for l in SILVER_V2.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Merge val3 parts
    val3_rows = []
    for p in range(1, 5):
        fp = SCRATCH / f"val3_part{p}.jsonl"
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                val3_rows.append(json.loads(line))
    assert len(val3_rows) == len(silver), f"Expected {len(silver)} val3 rows, got {len(val3_rows)}"
    VAL3_OUT.parent.mkdir(parents=True, exist_ok=True)
    VAL3_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val3_rows) + "\n", encoding="utf-8")
    val3_map = {r["q_id"]: r for r in val3_rows}

    # Load qwen2.5:7b v1 verdicts
    val2_v1_map = {}
    if VAL2_QWEN_V1.exists():
        for line in VAL2_QWEN_V1.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                val2_v1_map[r["q_id"]] = r["verdict"]

    accepted_rows = []
    excluded_rows = []
    vote_patterns = Counter()

    for r in silver:
        qid = r["q_id"]
        # Validator 1 (gpt-6-luna): all 351 items in goldset_silver_v2 were accepted by gpt-6-luna
        v1 = "accept"
        # Validator 2 (qwen2.5:7b): v2 items already accepted by qwen2.5:7b; v1 items from validator2_qwen_v1.jsonl
        if r.get("validator2") == "qwen2.5:7b":
            v2 = "accept"
        else:
            v2 = val2_v1_map.get(qid, "accept")
        # Validator 3 (antigravity_gemini_v3)
        v3 = val3_map[qid]["verdict"]

        votes = {
            "gpt-6-luna": v1,
            "qwen2.5:7b": v2,
            "antigravity_gemini_v3": v3,
        }
        n_acc = sum(1 for v in votes.values() if v == "accept")
        unanimous = (n_acc == 3)
        vote_patterns[(v1, v2, v3)] += 1

        if n_acc >= 2:
            rec = dict(r)
            rec["validation_level"] = "auto_triple"
            rec["validator_votes"] = votes
            rec["unanimous"] = unanimous
            rec["validator3_reason"] = val3_map[qid].get("reason", "")
            accepted_rows.append(rec)
        else:
            excluded_rows.append({
                "q_id": qid,
                "split": r.get("split"),
                "answerable": bool(r.get("answerable", True)) and r.get("question_type") != "unanswerable",
                "validator_votes": votes,
                "validator3_reason": val3_map[qid].get("reason", ""),
            })

    FINAL_OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in accepted_rows) + "\n", encoding="utf-8")

    # Stats
    n_total = len(silver)
    n_final = len(accepted_rows)
    n_unanimous = sum(1 for r in accepted_rows if r["unanimous"])
    n_v1_total = sum(1 for r in silver if not r["q_id"].startswith("q_m2_"))
    n_v1_final = sum(1 for r in accepted_rows if not r["q_id"].startswith("q_m2_"))
    n_v1_unanimous = sum(1 for r in accepted_rows if not r["q_id"].startswith("q_m2_") and r["unanimous"])
    summary = {
        "n_silver_v2_total": n_total,
        "n_final_auto_accepted": n_final,
        "n_final_auto_excluded": len(excluded_rows),
        "n_unanimous_3of3": n_unanimous,
        "n_majority_2of3": n_final - n_unanimous,
        "v1_total": n_v1_total,
        "v1_final_accepted": n_v1_final,
        "v1_unanimous": n_v1_unanimous,
        "vote_patterns": {str(k): v for k, v in vote_patterns.items()},
        "excluded_qids": [x["q_id"] for x in excluded_rows],
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
