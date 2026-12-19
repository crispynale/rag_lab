"""Mission 5 Block A (Step 3 scoring):
Combine Validator 1 (gpt-6-luna), Validator 2 (qwen2.5:7b), and Validator 3 (antigravity_gemini_v3)
on the 240 blind error-injection items (120 clean + 120 corrupted across 5 error types).
Computes sensitivity (recall of injected errors) per type and per validator + panel majority rule (>=2/3 accept -> reject if <=1/3 accept, and unanimous 3/3 rule),
plus false rejection rate on the 120 clean originals, all with exact Clopper-Pearson 95% CIs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
sys.path.insert(0, str(ROOT))
from rag_lab.eval.metrics import clopper_pearson_ci as cp

SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
OUT_DIR = ROOT / "results" / "m5_blockA"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    run_tag = sys.argv[1] if len(sys.argv) > 1 else "round1"
    keys = load_jsonl(OUT_DIR / f"errinj_{run_tag}_key.jsonl")
    v1 = {r["eval_id"]: r["verdict"] for r in load_jsonl(OUT_DIR / f"errinj_{run_tag}_val1_gpt6.jsonl")}
    v2 = {r["eval_id"]: r["verdict"] for r in load_jsonl(OUT_DIR / f"errinj_{run_tag}_val2_qwen.jsonl")}
    v3 = {}
    for p in range(1, 5):
        for r in load_jsonl(SCRATCH / f"errinj_{run_tag}_val3_part{p}.jsonl"):
            v3[r["eval_id"]] = r["verdict"]
    assert len(v3) == len(keys), f"val3 count {len(v3)} != {len(keys)}"

    # Persist merged val3
    (OUT_DIR / f"errinj_{run_tag}_val3_gemini.jsonl").write_text(
        "\n".join(json.dumps({"eval_id": k["eval_id"], "validator": "antigravity_gemini_v3", "verdict": v3[k["eval_id"]]}) for k in keys) + "\n",
        encoding="utf-8",
    )

    err_types = ["a_wrong_answer", "b_wrong_quote", "c_missing_org_doc", "d_added_detail", "e_unans_answerable"]
    evaluators = {
        "val1_gpt6": lambda eid: v1[eid] == "reject",
        "val2_qwen": lambda eid: v2[eid] == "reject",
        "val3_gemini": lambda eid: v3[eid] == "reject",
        "panel_majority_reject": lambda eid: sum(x == "reject" for x in (v1[eid], v2[eid], v3[eid])) >= 2,
        "panel_any_reject_unanimous_accept": lambda eid: sum(x == "reject" for x in (v1[eid], v2[eid], v3[eid])) >= 1,
    }

    report = {"run_tag": run_tag, "n_total": len(keys), "by_evaluator": {}}
    clean_unanimous_qids = []
    for k in keys:
        eid = k["eval_id"]
        if not k["is_corrupted"] and v1[eid] == "accept" and v2[eid] == "accept" and v3[eid] == "accept":
            clean_unanimous_qids.append(k["orig_q_id"])

    for name, is_rej in evaluators.items():
        clean_items = [k for k in keys if not k["is_corrupted"]]
        corr_items = [k for k in keys if k["is_corrupted"]]
        fp_k = sum(1 for k in clean_items if is_rej(k["eval_id"]))
        tp_all = sum(1 for k in corr_items if is_rej(k["eval_id"]))
        by_type = {}
        for et in err_types:
            sub = [k for k in corr_items if k["error_type"] == et]
            caught = sum(1 for k in sub if is_rej(k["eval_id"]))
            by_type[et] = cp(caught, len(sub))
        report["by_evaluator"][name] = {
            "overall_sensitivity": cp(tp_all, len(corr_items)),
            "false_rejection_rate": cp(fp_k, len(clean_items)),
            "by_error_type": by_type,
        }

    report["clean_unanimous_orig_qids"] = sorted(set(clean_unanimous_qids))
    report["n_clean_unanimous"] = len(clean_unanimous_qids)
    out_p = OUT_DIR / f"errinj_{run_tag}_summary.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console print
    for name, d in report["by_evaluator"].items():
        s = d["overall_sensitivity"]
        f = d["false_rejection_rate"]
        mins = min(v["mean"] for v in d["by_error_type"].values())
        print(f"{name:34s} | sens={s['mean']*100:5.1f}% [{s['ci_low']*100:4.1f},{s['ci_high']*100:4.1f}] | min_type={mins*100:5.1f}% | FRR={f['mean']*100:4.1f}% [{f['ci_low']*100:4.1f},{f['ci_high']*100:4.1f}]")
        for et, v in d["by_error_type"].items():
            print(f"    {et:22s}: {v['k']:2d}/{v['n']:2d} = {v['mean']*100:5.1f}% [{v['ci_low']*100:4.1f}%, {v['ci_high']*100:4.1f}%]")


if __name__ == "__main__":
    main()
