"""Mission 5 Block A (Step 4):
Sensitivity Analysis of main RQ1 (P1-P7 + best pipeline) and RQ2 (C1-C3 on full & hard subsets) conclusions across:
  (i)   full_final_auto: all records accepted by auto_triple majority rule (eval/goldset_final_auto.jsonl)
  (ii)  unanimous_only:  only unanimous=True (3/3 validators accepted)
  (iii) errinj_clean_unanimous: only clean originals that also passed the blind error-injection test with 3/3 unanimous accept
Checks whether system rankings and statistical significance (paired bootstrap + Holm) are preserved.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
sys.path.insert(0, str(ROOT))
from rag_lab.eval.metrics import clopper_pearson_ci as cp

OUT_DIR = ROOT / "results" / "m5_blockA"
FINAL_AUTO = ROOT / "eval" / "goldset_final_auto.jsonl"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def paired_bootstrap_p(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 42) -> dict:
    assert len(a) == len(b) and len(a) > 0
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    p_two = 2.0 * min(sum(1 for x in boots if x <= 0) / n_boot, sum(1 for x in boots if x >= 0) / n_boot)
    return {"n": n, "diff": round(obs, 4), "ci_low": round(ci_lo, 4), "ci_high": round(ci_hi, 4), "p_value": round(min(1.0, p_two), 4)}


def main() -> None:
    final_rows = load_jsonl(FINAL_AUTO)
    errinj_summary = json.loads((OUT_DIR / "errinj_round1_summary.json").read_text(encoding="utf-8"))
    clean_unanimous_set = set(errinj_summary["clean_unanimous_orig_qids"])

    # Subsets on test split
    test_final_ids = {r["q_id"] for r in final_rows if r.get("split") == "test" and not r["q_id"].startswith("q_m2_")}
    test_unanimous_ids = {r["q_id"] for r in final_rows if r.get("split") == "test" and not r["q_id"].startswith("q_m2_") and r.get("unanimous")}
    test_errinj_clean_ids = test_final_ids & clean_unanimous_set

    subsets = {
        "i_full_final_auto": test_final_ids,
        "ii_unanimous_3of3": test_unanimous_ids,
        "iii_errinj_clean_unanimous": test_errinj_clean_ids,
    }

    # RQ1 retrieval per_question.csv (exp_plan_v1 P1-P7 + best docling_t1_rrf_bge + avara_like)
    exp_dir = ROOT / "results" / "exp_plan_v1"
    rq1_files = {
        "avara_like_t0": exp_dir / "exp_plan_v1__c22_pymupdf_text_recursive_400_60_t0__avara_like__test" / "per_question.csv",
        "center_t0_rrf": exp_dir / "exp_plan_v1__c22_pymupdf_text_recursive_400_60_t0__hybrid_rrf__test" / "per_question.csv",
        "t1_rrf": exp_dir / "exp_plan_v1__c22_pymupdf_text_recursive_400_60_t1__hybrid_rrf__test" / "per_question.csv",
        "t0_rrf_bge": exp_dir / "exp_plan_v1__c22_pymupdf_text_recursive_400_60_t0__hybrid_rrf_bge__test" / "per_question.csv",
        "docling_t1_rrf_bge": ROOT / "results" / "dev_improvements" / "posthoc_test__docling_t1_rrf_bge" / "per_question.csv",
    }
    rq1_maps = {}
    for name, fp in rq1_files.items():
        if fp.exists():
            m = {}
            with fp.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if str(row.get("answerable", "True")).lower() == "true":
                        m[row["q_id"]] = float(row.get("recall@5", 0.0))
            rq1_maps[name] = m

    rq1_out = {}
    for sname, qset in subsets.items():
        s_res = {"systems": {}, "paired_vs_center": {}}
        common = sorted(qset & set.intersection(*(set(m.keys()) for m in rq1_maps.values())))
        s_res["n_answerable_test"] = len(common)
        for name, m in rq1_maps.items():
            vals = [m[q] for q in common]
            hits = sum(1 for v in vals if v >= 0.5)
            s_res["systems"][name] = cp(hits, len(common))
        if "center_t0_rrf" in rq1_maps and len(common) >= 5:
            base = [rq1_maps["center_t0_rrf"][q] for q in common]
            for cand in ["t1_rrf", "t0_rrf_bge", "docling_t1_rrf_bge", "avara_like_t0"]:
                if cand in rq1_maps:
                    s_res["paired_vs_center"][cand] = paired_bootstrap_p([rq1_maps[cand][q] for q in common], base)
        rq1_out[sname] = s_res

    # RQ2 generation contours (full test + hard_ans subset)
    gen_dir = ROOT / "results" / "report_generation_2026-12-19"
    hard_summary = json.loads((ROOT / "results" / "m2_block1" / "hard_subset_summary.json").read_text(encoding="utf-8"))
    hard_qids = set(hard_summary.get("hard_answerable_qids", []))
    if not hard_qids:
        # fallback: non-parametric answerable test qids
        gen_sum = json.loads((gen_dir / "generation_summary.json").read_text(encoding="utf-8"))
        param_qids = set(gen_sum.get("parametric_knowledge_qids", []))
        hard_qids = test_final_ids - param_qids

    rq2_files = {
        "C1_cloud": gen_dir / "test_contour1_cloud_filesearch" / "predictions.jsonl",
        "C2_hybrid": gen_dir / "test_contour2_hybrid_gpt6luna" / "predictions.jsonl",
        "C3_qwen7b": gen_dir / "test_contour3_local_qwen2_5_7b" / "predictions.jsonl",
        "C3_gemma4": ROOT / "results" / "m2_block4" / "gemma4_e2b_think_off_test.jsonl",
        "ctrl_no_context": gen_dir / "test_ctrl_no_context" / "predictions.jsonl",
        "ctrl_oracle": gen_dir / "test_ctrl_oracle" / "predictions.jsonl",
    }
    rq2_maps = {name: {r["q_id"]: float(r.get("correctness", 0.0)) for r in load_jsonl(fp)} for name, fp in rq2_files.items() if fp.exists()}

    rq2_out = {}
    for sname, qset in subsets.items():
        common_full = sorted(qset & set.intersection(*(set(m.keys()) for m in rq2_maps.values())))
        common_hard = sorted((qset & hard_qids) & set.intersection(*(set(m.keys()) for m in rq2_maps.values())))
        full_scores = {name: round(sum(m[q] for q in common_full) / len(common_full), 4) if common_full else None for name, m in rq2_maps.items()}
        hard_scores = {name: round(sum(m[q] for q in common_hard) / len(common_hard), 4) if common_hard else None for name, m in rq2_maps.items()}
        order_full = sorted(["C1_cloud", "C2_hybrid", "C3_qwen7b", "C3_gemma4"], key=lambda k: full_scores[k] or 0, reverse=True)
        order_hard = sorted(["C1_cloud", "C2_hybrid", "C3_qwen7b", "C3_gemma4"], key=lambda k: hard_scores[k] or 0, reverse=True)
        rq2_out[sname] = {
            "n_full": len(common_full),
            "n_hard": len(common_hard),
            "full_correctness": full_scores,
            "hard_correctness": hard_scores,
            "ranking_full": order_full,
            "ranking_hard": order_hard,
            "c2_vs_c1_full": paired_bootstrap_p([rq2_maps["C2_hybrid"][q] for q in common_full], [rq2_maps["C1_cloud"][q] for q in common_full]) if len(common_full) >= 5 else None,
            "c2_vs_c3qwen_full": paired_bootstrap_p([rq2_maps["C2_hybrid"][q] for q in common_full], [rq2_maps["C3_qwen7b"][q] for q in common_full]) if len(common_full) >= 5 else None,
        }

    out = {"rq1_sensitivity": rq1_out, "rq2_sensitivity": rq2_out}
    (OUT_DIR / "sensitivity_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
