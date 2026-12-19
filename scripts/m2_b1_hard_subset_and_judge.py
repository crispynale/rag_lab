"""Mission 2 Block 1.1: 3x no_context hard-subset stability & blind 150-answer export for Judge #2.

- Runs 3 independent no_context passes on split=test (n=113) with gpt-6-luna and judges them.
- Defines hard_subset: answerable test questions where no_context gets correctness < 1.0 in ALL 3 runs
  (plus all unanswerable test questions for abstention evaluation, and reports answerable-only hard too).
- Recomputes Phase C metrics (Cloud file_search, Hybrid gpt-6-luna, Local qwen2.5:7b, Oracle)
  on BOTH Full Test and Hard Subset with 95% bootstrap CIs and paired bootstrap.
- Exports eval/m2_dual_judge_blind_150.jsonl (150 stratified answers across C1/C2/C3 with model & Judge 1 stripped)
  plus eval/m2_dual_judge_key_150.jsonl (hidden key for post-scoring agreement calculation).
"""

from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import bootstrap_ci, compare_runs
from rag_lab.generation.generators import OpenAIGenerator
from rag_lab.generation.judge import judge_answer
from rag_lab.secrets import get_openai_key

PHASE_C_DIR = ROOT / "results" / "report_generation_2026-12-19"
OUT_DIR = ROOT / "results" / "m2_block1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _summarize_subset(preds: List[Dict[str, Any]], allowed_qids: set) -> Dict[str, Any]:
    sub = [r for r in preds if r["q_id"] in allowed_qids]
    ans = [r for r in sub if r["answerable"]]
    unans = [r for r in sub if not r["answerable"]]
    corr_all = bootstrap_ci([r["correctness"] for r in sub], seed=42)
    corr_ans = bootstrap_ci([r["correctness"] for r in ans], seed=42) if ans else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    faith_ans = bootstrap_ci([r["faithfulness"] for r in ans], seed=42) if ans else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    abst_rec = sum(1 for r in unans if r["abstained"]) / max(1, len(unans))
    false_abst = sum(1 for r in ans if r["abstained"]) / max(1, len(ans))
    total_abst = sum(1 for r in sub if r["abstained"])
    abst_prec = sum(1 for r in unans if r["abstained"]) / max(1, total_abst)
    return {
        "n_total": len(sub),
        "n_ans": len(ans),
        "n_unans": len(unans),
        "correctness_all": corr_all,
        "correctness_ans": corr_ans,
        "faithfulness_ans": faith_ans,
        "abstention_recall": round(abst_rec, 4),
        "abstention_precision": round(abst_prec, 4),
        "false_abstention_rate": round(false_abst, 4),
    }


def main() -> int:
    assert_budget_available(0.25)
    silver = _load_jsonl(ROOT / "eval" / "goldset_silver.jsonl")
    test_qs = [q for q in silver if q.get("split") == "test"]
    q_by_id = {q["q_id"]: q for q in test_qs}

    # Run 1 already exists from Phase C
    run1_preds = _load_jsonl(PHASE_C_DIR / "test_ctrl_no_context" / "predictions.jsonl")
    run_maps: List[Dict[str, float]] = [{r["q_id"]: float(r["correctness"]) for r in run1_preds}]

    key = get_openai_key()
    assert key, "OpenAI key required"
    gen = OpenAIGenerator(model="gpt-6-luna")
    sys_no_ctx = (
        "Answer the user's question concisely in the same language as the question. "
        "If you are not sure about the exact internal rule of the named organization, say that you do not know."
    )

    for run_idx in (2, 3):
        cache_p = OUT_DIR / f"no_context_run{run_idx}.jsonl"
        if cache_p.exists():
            preds = _load_jsonl(cache_p)
        else:
            print(f"[hard-subset] Running no_context pass {run_idx}/3 on {len(test_qs)} test questions...", flush=True)
            preds = []
            gen_in = gen_out = j_in = j_out = 0
            gen_cost = j_cost = 0.0

            def _one(q: Dict[str, Any]) -> Dict[str, Any]:
                g = gen.generate(sys_no_ctx, q["question"], max_tokens=200)
                j, jit, jot = judge_answer(
                    gen.client,
                    "gpt-6-luna",
                    q,
                    g["answer"],
                    "(no context provided)",
                )
                jcost = (jit / 1_000_000) * 0.10 + (jot / 1_000_000) * 0.50
                return {
                    "q_id": q["q_id"],
                    "answerable": bool(q.get("answerable", True)),
                    "answer": g["answer"],
                    "correctness": float(j["correctness"]),
                    "abstained": bool(j["abstained"]),
                    "gen_in": g["input_tokens"],
                    "gen_out": g["output_tokens"],
                    "gen_cost": g["cost_usd"],
                    "j_in": jit,
                    "j_out": jot,
                    "j_cost": round(jcost, 6),
                }

            with ThreadPoolExecutor(max_workers=8) as ex:
                futs = [ex.submit(_one, q) for q in test_qs]
                for f in as_completed(futs):
                    r = f.result()
                    preds.append(r)
                    gen_in += r["gen_in"]
                    gen_out += r["gen_out"]
                    gen_cost += r["gen_cost"]
                    j_in += r["j_in"]
                    j_out += r["j_out"]
                    j_cost += r["j_cost"]
            preds.sort(key=lambda x: x["q_id"])
            cache_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
            log_api_cost("M2-B1", f"no_context_run{run_idx}:gen", "gpt-6-luna", len(preds), gen_in, gen_out, gen_cost, f"3x stability pass {run_idx}")
            log_api_cost("M2-B1", f"no_context_run{run_idx}:judge", "gpt-6-luna", len(preds), j_in, j_out, j_cost, f"3x stability judge {run_idx}")
        run_maps.append({r["q_id"]: float(r["correctness"]) for r in preds})

    # Classify hard subset: answerable questions where correctness < 1.0 in ALL 3 runs
    ans_qids = [q["q_id"] for q in test_qs if q.get("answerable", True)]
    unans_qids = [q["q_id"] for q in test_qs if not q.get("answerable", True)]
    hard_ans_qids = {qid for qid in ans_qids if all(rm.get(qid, 0.0) < 1.0 for rm in run_maps)}
    ever_correct_qids = {qid for qid in ans_qids if any(rm.get(qid, 0.0) >= 1.0 for rm in run_maps)}
    always_correct_qids = {qid for qid in ans_qids if all(rm.get(qid, 0.0) >= 1.0 for rm in run_maps)}
    hard_all_qids = hard_ans_qids | set(unans_qids)
    full_all_qids = set(q_by_id.keys())

    print(
        f"[hard-subset] Answerable test={len(ans_qids)} | Hard (0/3 full-correct)={len(hard_ans_qids)} "
        f"| Ever-correct (>=1/3)={len(ever_correct_qids)} | Always-correct (3/3)={len(always_correct_qids)}",
        flush=True,
    )

    contours = [
        "test_ctrl_no_context",
        "test_contour1_cloud_filesearch",
        "test_contour2_hybrid_gpt6luna",
        "test_contour3_local_qwen2_5_7b",
        "test_ctrl_oracle",
    ]
    comparison: Dict[str, Any] = {}
    for cname in contours:
        preds = _load_jsonl(PHASE_C_DIR / cname / "predictions.jsonl")
        comparison[cname] = {
            "full_test": _summarize_subset(preds, full_all_qids),
            "hard_subset_all": _summarize_subset(preds, hard_all_qids),
            "hard_subset_ans_only": _summarize_subset(preds, hard_ans_qids),
        }

    # Unanswerable breakdown by unanswerable_kind (out_of_corpus vs in_corpus_hard)
    unans_breakdown: Dict[str, Any] = {}
    for cname in contours:
        preds = _load_jsonl(PHASE_C_DIR / cname / "predictions.jsonl")
        ooc = [r for r in preds if not r["answerable"] and (q_by_id[r["q_id"]].get("unanswerable_kind") == "out_of_corpus")]
        inc = [r for r in preds if not r["answerable"] and (q_by_id[r["q_id"]].get("unanswerable_kind") != "out_of_corpus")]
        unans_breakdown[cname] = {
            "out_of_corpus_n": len(ooc),
            "out_of_corpus_abst_rec": round(sum(1 for r in ooc if r["abstained"]) / max(1, len(ooc)), 4),
            "in_corpus_hard_n": len(inc),
            "in_corpus_hard_abst_rec": round(sum(1 for r in inc if r["abstained"]) / max(1, len(inc)), 4),
        }

    summary = {
        "n_test_total": len(test_qs),
        "n_test_ans": len(ans_qids),
        "n_test_unans": len(unans_qids),
        "n_hard_ans": len(hard_ans_qids),
        "n_ever_correct_no_ctx": len(ever_correct_qids),
        "n_always_correct_no_ctx": len(always_correct_qids),
        "hard_ans_qids": sorted(hard_ans_qids),
        "ever_correct_no_ctx_qids": sorted(ever_correct_qids),
        "contours": comparison,
        "unanswerable_breakdown_v1": unans_breakdown,
    }
    (OUT_DIR / "hard_subset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Export blinded 150-answer stratified sample (50 from C1, 50 from C2, 50 from C3 qwen2.5:7b) for independent Judge #2
    rng = random.Random(42)
    blind_items = []
    key_items = []
    idx_counter = 0
    for cname in ("test_contour1_cloud_filesearch", "test_contour2_hybrid_gpt6luna", "test_contour3_local_qwen2_5_7b"):
        preds = _load_jsonl(PHASE_C_DIR / cname / "predictions.jsonl")
        sample = rng.sample(preds, min(50, len(preds)))
        for r in sample:
            idx_counter += 1
            bid = f"b_{idx_counter:03d}"
            blind_items.append({
                "blind_id": bid,
                "answerable": r["answerable"],
                "language": r["language"],
                "question": r["question"],
                "short_answer": r["short_answer"],
                "generated_answer": r["generated_answer"],
            })
            key_items.append({
                "blind_id": bid,
                "contour": cname,
                "q_id": r["q_id"],
                "answerable": r["answerable"],
                "gpt6_correctness": r["correctness"],
                "gpt6_faithfulness": r["faithfulness"],
                "gpt6_abstained": r["abstained"],
            })
    # Shuffle blind order so Judge #2 has zero ordering clue
    perm = list(range(len(blind_items)))
    rng.shuffle(perm)
    blind_shuffled = [blind_items[i] for i in perm]
    key_shuffled = [key_items[i] for i in perm]

    (ROOT / "eval" / "m2_dual_judge_blind_150.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in blind_shuffled) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "m2_dual_judge_key_150.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in key_shuffled) + "\n", encoding="utf-8"
    )
    print(f"[hard-subset] Wrote summary -> {OUT_DIR / 'hard_subset_summary.json'} and 150 blinded items -> eval/m2_dual_judge_blind_150.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
