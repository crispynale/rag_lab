"""Mission 3 Block 4 (Part 2): Exact post-hoc test metrics for pure pre-generation reranker gates
and full-context (untruncated) gpt-6-luna abstention calibration vs false abstention tradeoff curve.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import clopper_pearson_ci
from rag_lab.generation.generators import OpenAIGenerator
from rag_lab.generation.prompts import PROMPT_VARIANTS

OUT_DIR = ROOT / "results" / "m3_block4"


def _is_abstention(ans: str) -> bool:
    low = (ans or "").lower()
    cues = [
        "не найдено", "нет информации", "не содержит", "не указано", "не упоминается",
        "отсутствует в", "недостаточно информации", "не могу ответить", "нет данных",
        "not found", "no information", "does not contain", "does not mention", "not specified",
        "insufficient information", "cannot answer", "not in the provided", "not mentioned",
        "не представлен", "нет сведений", "не описано", "в предоставленных документах нет",
        "no direct answer", "unable to answer",
    ]
    return any(c in low for c in cues)


def _summarize(rows, ab_flags):
    ans = [(r, a) for r, a in zip(rows, ab_flags) if r["answerable"]]
    ooc = [(r, a) for r, a in zip(rows, ab_flags) if r["unanswerable_kind"] == "out_of_corpus"]
    ich = [(r, a) for r, a in zip(rows, ab_flags) if r["unanswerable_kind"] == "in_corpus_hard"]
    unans = ooc + ich
    tp = sum(1 for _, a in unans if a)
    fp = sum(1 for _, a in ans if a)
    return {
        "false_abstention_ans": clopper_pearson_ci(fp, len(ans)),
        "ooc_abstention_recall": clopper_pearson_ci(sum(1 for _, a in ooc if a), len(ooc)),
        "ich_abstention_recall": clopper_pearson_ci(sum(1 for _, a in ich if a), len(ich)),
        "all_unans_recall": clopper_pearson_ci(tp, len(unans)),
        "abstention_precision": clopper_pearson_ci(tp, tp + fp) if (tp + fp) else clopper_pearson_ci(0, 1),
    }


def main() -> int:
    cache = json.loads((OUT_DIR / "b4_retrieval_cache.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT_DIR / "block4_weak_spots_summary.json").read_text(encoding="utf-8"))
    test_rows = cache["test_rows"]

    # Load full chunk texts from c22_docling_md_recursive_400_60_t1
    cby = {}
    for ln in (ROOT / "data/chunks/c22_docling_md_recursive_400_60_t1/chunks.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            c = json.loads(ln)
            cby[c["chunk_id"]] = c["text"]

    # 1. Pure pre-generation reranker gate on test (model-agnostic, zero LLM calls when gated!)
    pure_gates = {}
    for label, tau in [("tau_0_15_zero_dev_far", 0.15), ("tau_0_652_dev_5pct_far", 0.652), ("tau_0_85_high_recall", 0.85)]:
        flags = [r["top1_score"] < tau for r in test_rows]
        pure_gates[label] = {"tau": tau, **_summarize(test_rows, flags)}

    # 2. Full-context gpt-6-luna: baseline production prompt vs tau_0.15 vs tau_0.652 vs 2-stage verifier
    assert_budget_available(0.10)
    gen = OpenAIGenerator(model="gpt-6-luna")
    sys_prod = PROMPT_VARIANTS["gen_v4_strict_abstain"]
    sys_ver = (
        "You check whether retrieved corporate excerpts contain enough information to answer a user question. "
        "Output ONLY JSON: {\"answerable\": true} or {\"answerable\": false}. "
        "Return false ONLY if the excerpts clearly lack the specific fact/number/rule asked for "
        "(even if they mention the same organization). If the excerpts answer the question directly or via straightforward reading, return true."
    )

    def _one(row):
        ctx = "\n\n".join(
            f"[Источник {i+1}: {c['doc_id']}]\n{cby.get(c['chunk_id'], c['text'])}"
            for i, c in enumerate(row["contexts"][:5])
        )
        up = f"Контекст:\n{ctx}\n\nВопрос: {row['question']}"
        g1 = gen.generate(sys_prod, up, max_tokens=180)
        ab_base = _is_abstention(g1.get("answer", ""))
        g2 = gen.generate(sys_ver, up, max_tokens=40)
        vtxt = (g2.get("answer") or "").lower()
        ver_ans = ("true" in vtxt) and ("false" not in vtxt)
        ab_ver = (not ver_ans) or ab_base
        return (
            ab_base,
            ab_ver,
            int(g1.get("input_tokens", 0)) + int(g2.get("input_tokens", 0)),
            int(g1.get("output_tokens", 0)) + int(g2.get("output_tokens", 0)),
            float(g1.get("cost_usd", 0.0)) + float(g2.get("cost_usd", 0.0)),
        )

    base_f, tau15_f, tau65_f, ver_f, combo_f = [], [], [], [], []
    tin = tout = 0
    cost = 0.0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for row, (ab_base, ab_ver, i_t, o_t, c) in zip(test_rows, ex.map(_one, test_rows)):
            base_f.append(ab_base)
            tau15_f.append((row["top1_score"] < 0.15) or ab_base)
            tau65_f.append((row["top1_score"] < 0.652) or ab_base)
            ver_f.append(ab_ver)
            combo_f.append((row["top1_score"] < 0.15) or ab_ver)
            tin += i_t; tout += o_t; cost += c

    log_api_cost(
        phase="M3-B4",
        script="m3_b4_abstention_fullctx.py",
        model="gpt-6-luna",
        api_calls=len(test_rows) * 2,
        input_tokens=tin,
        output_tokens=tout,
        cost_usd=cost,
        note="Full-context gpt-6-luna post-hoc test abstention calibration (gen_balanced + 2-stage verifier)",
    )

    fullctx = {
        "pure_reranker_gates_test": pure_gates,
        "gpt6_luna_full_context_test": {
            "baseline_gen_balanced": _summarize(test_rows, base_f),
            "reranker_tau_0_15_plus_gen": _summarize(test_rows, tau15_f),
            "reranker_tau_0_652_plus_gen": _summarize(test_rows, tau65_f),
            "two_stage_verifier_plus_gen": _summarize(test_rows, ver_f),
            "combo_tau_0_15_and_verifier": _summarize(test_rows, combo_f),
            "cost_usd": round(cost, 6),
        },
        "versioning_demo": summary["versioning_demo"],
    }
    (OUT_DIR / "abstention_fullctx_summary.json").write_text(
        json.dumps(fullctx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(fullctx, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
