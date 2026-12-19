"""Mission 3 Block 4: Weak-Spot Improvements (Dev exploration -> Post-hoc Test confirmation).

1. Short queries (short_kw = 0.30):
   - Tune trigger threshold N in {3, 4, 5} on dev (zero trigger on normal dev queries).
   - Compare (a) baseline, (b) title-based expansion (zero LLM), (c) lightweight LLM rewrite (gemma4:e2b think=False)
     on short_keywords (n=20) AND normal dev (n=97) + v1_test (n=93).
2. Pre-generation Abstention Calibration:
   - Retrieve top-5 + bge-reranker-v2-m3 top1_score on dev (97 ans, 7 out_of_corpus, 12 in_corpus_hard)
     and test (93 v1_test ans, 18 out_of_corpus, 16 in_corpus_hard).
   - Tune reranker threshold tau on dev (full tradeoff curve + tau* with FAR <= 5%).
   - Evaluate (i) baseline generation, (ii) reranker gate tau*, and (iii) two-stage evidence-sufficiency verifier
     post-hoc on test across ALL 3 generators: gpt-6-luna, gemma4:e2b (think=False), qwen2.5:7b.
3. Document Versioning (effective_date / superseded_by, only_current=True default):
   - Verify filtering of antikor_national_report_2021_ru (superseded by antikor_national_report_2024_ru).
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import clopper_pearson_ci
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator
from rag_lab.retrieval.query_enhancer import expand_short_query_with_titles
from rag_lab.retrieval.versioning import filter_current_hits, get_superseded_doc_ids, load_version_metadata

OUT_DIR = ROOT / "results" / "m3_block4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_doc_titles() -> List[Tuple[str, str]]:
    out = []
    with (ROOT / "corpus" / "manifest.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("status") == "active":
                out.append((row.get("source_org", ""), row.get("title", "")))
    return out


def _is_abstention(ans: str) -> bool:
    low = (ans or "").lower()
    cues = [
        "не найдено", "нет информации", "не содержит", "не указано", "не упоминается",
        "отсутствует в", "недостаточно информации", "не могу ответить", "нет данных",
        "not found", "no information", "does not contain", "does not mention", "not specified",
        "insufficient information", "cannot answer", "not in the provided", "not mentioned",
        "не представлен", "нет сведений", "не описано", "не регламентируется в предоставлен",
    ]
    return any(c in low for c in cues)


def run_retrieval_and_short_queries() -> Dict[str, Any]:
    cache_p = OUT_DIR / "b4_retrieval_cache.json"
    if cache_p.exists():
        print("[m3-b4] Loaded cached retrieval + short-query results.", flush=True)
        return json.loads(cache_p.read_text(encoding="utf-8"))

    # Pre-generate lightweight LLM rewrites for short_keywords (n=20) using gemma4:e2b (think=False)
    p100 = [json.loads(l) for l in (ROOT / "eval" / "goldset_perturbed_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sk_qs = [q for q in p100 if q.get("perturbation_type") == "short_keywords"]
    doc_titles = _load_doc_titles()

    # Tune N on dev answerable (n=97): find max N with 0% false trigger on normal dev queries
    v2 = [json.loads(l) for l in (ROOT / "eval" / "goldset_silver_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_ans = [q for q in v2 if q.get("split") == "dev" and q.get("answerable", True)]
    dev_word_counts = [len(re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", q["question"])) for q in dev_ans]
    n_tuning = {}
    for N in (3, 4, 5, 6):
        dev_trig = sum(1 for wc in dev_word_counts if wc <= N)
        sk_trig = sum(1 for q in sk_qs if len(re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", q["question"])) <= N)
        n_tuning[str(N)] = {"dev_normal_triggered": dev_trig, "dev_n": len(dev_ans), "short_kw_triggered": sk_trig, "short_kw_n": len(sk_qs)}
    # Pick N=4 (or highest N with 0 dev_normal triggers)
    best_N = max((int(k) for k, v in n_tuning.items() if v["dev_normal_triggered"] == 0), default=4)
    print(f"[m3-b4] Short-query N tuning on dev: {n_tuning} -> selected N={best_N}", flush=True)

    # Generate gemma4:e2b rewrites for short_keywords triggered by <= best_N
    ol = OllamaGenerator(model="gemma4:e2b", think=False)
    sk_rewrites = {}
    sk_title_exp = {}
    for q in sk_qs:
        pq = q["question"]
        exp_q, _ = expand_short_query_with_titles(pq, doc_titles, max_words=best_N)
        sk_title_exp[q["q_id"]] = exp_q
        wc = len(re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", pq))
        if wc <= best_N:
            sys_r = "Перепиши короткий поисковый запрос в один полный естественный вопрос на том же языке, сохраняя все названия организаций и термины. Выведи ТОЛЬКО переписанный вопрос."
            g = ol.generate(sys_r, f"Запрос: {pq}", max_tokens=60)
            sk_rewrites[q["q_id"]] = (g.get("answer") or pq).strip().splitlines()[0]
        else:
            sk_rewrites[q["q_id"]] = pq
    subprocess.run(["ollama", "stop", "gemma4:e2b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    (OUT_DIR / "sk_variants.json").write_text(
        json.dumps({"best_N": best_N, "n_tuning": n_tuning, "title_exp": sk_title_exp, "llm_rewrite": sk_rewrites}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Run .venv-retrieval ONCE to get:
    #  1) short_keywords R@5/MRR for baseline, title_exp, llm_rewrite
    #  2) top-5 chunks + bge-reranker-v2-m3 top1_score for dev (all 116) and test (93 v1_test + 34 unans = 127)
    #  3) versioning demo on antikor_national_report query
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    code = f"""
import json, sys, yaml
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import clopper_pearson_ci, bootstrap_ci
from rag_lab.retrieval.versioning import filter_current_hits, get_superseded_doc_ids

rcfg = yaml.safe_load((Path(r"{ROOT}") / "configs/retrieval/hybrid_rrf_bge.yaml").read_text(encoding="utf-8"))
eng = RetrievalEngine("c22_docling_md_recursive_400_60_t1", rcfg)
cby = {{c["chunk_id"]: c for c in eng.chunks}}

# 1. Short keywords (n=20)
p100 = [json.loads(l) for l in (Path(r"{ROOT}") / "eval/goldset_perturbed_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
sk_qs = [q for q in p100 if q.get("perturbation_type") == "short_keywords"]
sk_vars = json.loads((Path(r"{OUT_DIR}") / "sk_variants.json").read_text(encoding="utf-8"))

def eval_sk(q_fn):
    r5s, mrrs = [], []
    for q in sk_qs:
        hits, _ = eng.search(q_fn(q), top_k=10)
        evs = list(q.get("evidence") or []) + list(q.get("alt_evidence") or [])
        fr = None
        for h in hits:
            if any(chunk_matches_evidence(cby[h["chunk_id"]], e) for e in evs):
                fr = h["rank"]
                break
        r5s.append(1.0 if (fr is not None and fr <= 5) else 0.0)
        mrrs.append((1.0 / fr) if (fr is not None and fr <= 10) else 0.0)
    k5 = sum(1 for x in r5s if x >= 0.5)
    return {{"recall@5": clopper_pearson_ci(k5, len(r5s)), "mrr@10": bootstrap_ci(mrrs, seed=42)}}

sk_eval = {{
    "best_N": sk_vars["best_N"],
    "n_tuning": sk_vars["n_tuning"],
    "baseline_short_kw": eval_sk(lambda q: q["question"]),
    "title_expansion_short_kw": eval_sk(lambda q: sk_vars["title_exp"][q["q_id"]]),
    "llm_rewrite_gemma4_short_kw": eval_sk(lambda q: sk_vars["llm_rewrite"][q["q_id"]]),
}}
print("[sk_eval]", json.dumps(sk_eval, ensure_ascii=False), flush=True)

# 2. Retrieval cache for dev (all 116 in v2) & test (93 v1_test ans + 34 v2 unans)
v1 = [json.loads(l) for l in (Path(r"{ROOT}") / "eval/goldset_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
v1_test_ans = [q for q in v1 if q.get("split") == "test" and q.get("answerable", True) and q.get("evidence")]
v2 = [json.loads(l) for l in (Path(r"{ROOT}") / "eval/goldset_silver_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
dev_all = [q for q in v2 if q.get("split") == "dev"]
test_unans = [q for q in v2 if q.get("split") == "test" and not q.get("answerable", True)]
test_eval_set = v1_test_ans + test_unans

def fetch_contexts(qs):
    rows = []
    for q in qs:
        hits, _ = eng.search(q["question"], top_k=5)
        top1 = float(hits[0]["score"]) if hits else -10.0
        top2 = float(hits[1]["score"]) if len(hits) > 1 else -10.0
        ctx = [{{
            "chunk_id": h["chunk_id"],
            "doc_id": h["doc_id"],
            "score": round(float(h["score"]), 4),
            "text": cby[h["chunk_id"]]["text"][:700],
        }} for h in hits[:5]]
        rows.append({{
            "q_id": q["q_id"],
            "question": q["question"],
            "answerable": bool(q.get("answerable", True)),
            "unanswerable_kind": q.get("unanswerable_kind") or ("answerable" if q.get("answerable", True) else "unknown"),
            "top1_score": round(top1, 4),
            "top2_score": round(top2, 4),
            "contexts": ctx,
        }})
    return rows

dev_rows = fetch_contexts(dev_all)
test_rows = fetch_contexts(test_eval_set)

# 3. Document versioning demo on multi-edition antikor national report (2021 vs 2024)
v_queries = [
    "Каковы основные итоги Национального доклада о противодействии коррупции в Казахстане?",
    "Какие антикоррупционные меры отражены в Национальном докладе Агентства по противодействию коррупции?",
]
sup_ids = get_superseded_doc_ids()
ver_demo = []
for vq in v_queries:
    hits_all, _ = eng.search(vq, top_k=10)
    hits_cur = filter_current_hits(hits_all, only_current=True, superseded_ids=sup_ids)
    ver_demo.append({{
        "query": vq,
        "superseded_in_top5_unfiltered": [h["doc_id"] for h in hits_all[:5] if h["doc_id"] in sup_ids],
        "top5_unfiltered_docs": [h["doc_id"] for h in hits_all[:5]],
        "top5_only_current_docs": [h["doc_id"] for h in hits_cur[:5]],
        "superseded_in_top5_filtered": [h["doc_id"] for h in hits_cur[:5] if h["doc_id"] in sup_ids],
    }})

out = {{
    "short_query_eval": sk_eval,
    "dev_rows": dev_rows,
    "test_rows": test_rows,
    "versioning_demo": ver_demo,
}}
Path(r"{cache_p}").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print("[m3-b4] Retrieval cache saved.", flush=True)
"""
    subprocess.run([str(ret_py), "-c", code], cwd=str(ROOT), check=True)
    return json.loads(cache_p.read_text(encoding="utf-8"))


def calibrate_reranker_threshold_on_dev(dev_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ans = [r for r in dev_rows if r["answerable"]]
    ooc = [r for r in dev_rows if r["unanswerable_kind"] == "out_of_corpus"]
    ich = [r for r in dev_rows if r["unanswerable_kind"] == "in_corpus_hard"]

    curve = []
    # Sweep candidate thresholds across observed top1_score range
    scores = sorted({r["top1_score"] for r in dev_rows})
    taus = sorted({round(s, 3) for s in scores} | {-6.0, -4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0})
    best_tau = -999.0
    best_score = -1.0

    for tau in taus:
        far = sum(1 for r in ans if r["top1_score"] < tau) / max(1, len(ans))
        ooc_rec = sum(1 for r in ooc if r["top1_score"] < tau) / max(1, len(ooc))
        ich_rec = sum(1 for r in ich if r["top1_score"] < tau) / max(1, len(ich))
        tot_unans_rec = (sum(1 for r in ooc if r["top1_score"] < tau) + sum(1 for r in ich if r["top1_score"] < tau)) / max(1, len(ooc) + len(ich))
        if far <= 0.051 and tot_unans_rec > best_score:
            best_score = tot_unans_rec
            best_tau = tau
        if tau in (-6.0, -4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0) or tau == best_tau:
            curve.append({
                "tau": tau,
                "dev_far_ans": round(far, 4),
                "dev_ooc_rec": round(ooc_rec, 4),
                "dev_ich_rec": round(ich_rec, 4),
                "dev_all_unans_rec": round(tot_unans_rec, 4),
            })

    return {
        "selected_tau_dev": best_tau,
        "dev_counts": {"ans": len(ans), "out_of_corpus": len(ooc), "in_corpus_hard": len(ich)},
        "dev_score_medians": {
            "ans": sorted(r["top1_score"] for r in ans)[len(ans) // 2],
            "out_of_corpus": sorted(r["top1_score"] for r in ooc)[len(ooc) // 2],
            "in_corpus_hard": sorted(r["top1_score"] for r in ich)[len(ich) // 2],
        },
        "tradeoff_curve_dev": curve,
    }


def eval_abstention_models(dev_rows: List[Dict[str, Any]], test_rows: List[Dict[str, Any]], tau_star: float) -> Dict[str, Any]:
    """Evaluate baseline vs reranker gate (tau*) vs two-stage evidence-sufficiency gate on test (post-hoc) for all 3 generators."""
    out_p = OUT_DIR / "abstention_models_eval.json"
    results: Dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}

    sys_gen = (
        "Ты — корпоративный ИИ-ассистент. Отвечай строго на основе приведённых фрагментов документов. "
        "Если в фрагментах нет прямого ответа на заданный вопрос (даже если документ относится к той же организации), "
        "ОБЯЗАТЕЛЬНО ответь: «В предоставленных документах нет информации для ответа на этот вопрос.»"
    )
    sys_ver = (
        "Ты — строгий верификатор достаточности доказательств для RAG. "
        "Проверь, содержат ли приведённые фрагменты ПРЯМОЙ и ДОСТАТОЧНЫЙ ответ именно на заданный вопрос. "
        "Если фрагменты лишь косвенно относятся к той же организации/теме, но НЕ отвечают на конкретный вопрос — ответь NO. "
        "Выведи ТОЛЬКО JSON: {\"sufficient\": true} или {\"sufficient\": false}."
    )

    def _fmt_ctx(row: Dict[str, Any]) -> str:
        return "\n\n".join(f"[{i+1}] ({c['doc_id']}): {c['text'][:450]}" for i, c in enumerate(row["contexts"][:5]))

    def _summarize(flags: List[Tuple[Dict[str, Any], bool]]) -> Dict[str, Any]:
        ans = [(r, ab) for r, ab in flags if r["answerable"]]
        ooc = [(r, ab) for r, ab in flags if r["unanswerable_kind"] == "out_of_corpus"]
        ich = [(r, ab) for r, ab in flags if r["unanswerable_kind"] == "in_corpus_hard"]
        unans = ooc + ich
        tp = sum(1 for _, ab in unans if ab)
        fp = sum(1 for _, ab in ans if ab)
        prec = clopper_pearson_ci(tp, tp + fp) if (tp + fp) > 0 else clopper_pearson_ci(0, 1)
        return {
            "false_abstention_ans": clopper_pearson_ci(fp, len(ans)),
            "ooc_abstention_recall": clopper_pearson_ci(sum(1 for _, ab in ooc if ab), len(ooc)),
            "ich_abstention_recall": clopper_pearson_ci(sum(1 for _, ab in ich if ab), len(ich)),
            "all_unans_recall": clopper_pearson_ci(tp, len(unans)),
            "abstention_precision": prec,
        }

    for mk in ("gpt6_luna", "gemma4_e2b", "qwen2_5_7b"):
        if mk in results:
            print(f"  [cache] abstention {mk}", flush=True)
            continue

        is_openai = mk == "gpt6_luna"
        if is_openai:
            assert_budget_available(0.15)
            gen = OpenAIGenerator(model="gpt-6-luna")
        elif mk == "gemma4_e2b":
            gen = OllamaGenerator(model="gemma4:e2b", think=False)
        else:
            gen = OllamaGenerator(model="qwen2.5:7b")

        tin = tout = calls = 0
        cost = 0.0

        def _eval_row(row: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, bool, int, int, float]:
            ctx = _fmt_ctx(row)
            up = f"Контекст:\n{ctx}\n\nВопрос: {row['question']}"
            # 1) Direct generation
            g1 = gen.generate(sys_gen, up, max_tokens=110)
            ab_base = _is_abstention(g1.get("answer", ""))
            # 2) Two-stage evidence-sufficiency verifier
            g2 = gen.generate(sys_ver, up, max_tokens=40)
            vtxt = (g2.get("answer") or "").lower()
            ver_suf = ("true" in vtxt) and ("false" not in vtxt)
            ab_ver = (not ver_suf) or ab_base
            i_t = int(g1.get("input_tokens", 0)) + int(g2.get("input_tokens", 0))
            o_t = int(g1.get("output_tokens", 0)) + int(g2.get("output_tokens", 0))
            c = float(g1.get("cost_usd", 0.0)) + float(g2.get("cost_usd", 0.0))
            return row, ab_base, ab_ver, i_t, o_t, c

        base_flags, tau_flags, ver_flags, combo_flags = [], [], [], []
        if is_openai:
            with ThreadPoolExecutor(max_workers=8) as ex:
                for row, ab_base, ab_ver, i_t, o_t, c in ex.map(_eval_row, test_rows):
                    ab_tau = (row["top1_score"] < tau_star) or ab_base
                    ab_combo = (row["top1_score"] < tau_star) or ab_ver
                    base_flags.append((row, ab_base))
                    tau_flags.append((row, ab_tau))
                    ver_flags.append((row, ab_ver))
                    combo_flags.append((row, ab_combo))
                    tin += i_t; tout += o_t; cost += c; calls += 2
            log_api_cost(
                phase="M3-B4",
                script="m3_b4_weak_spots.py",
                model="gpt-6-luna",
                api_calls=calls,
                input_tokens=tin,
                output_tokens=tout,
                cost_usd=cost,
                note=f"Post-hoc test abstention eval (baseline + 2-stage verifier) on {len(test_rows)} Qs",
            )
        else:
            for idx, row in enumerate(test_rows, 1):
                row, ab_base, ab_ver, _, _, _ = _eval_row(row)
                ab_tau = (row["top1_score"] < tau_star) or ab_base
                ab_combo = (row["top1_score"] < tau_star) or ab_ver
                base_flags.append((row, ab_base))
                tau_flags.append((row, ab_tau))
                ver_flags.append((row, ab_ver))
                combo_flags.append((row, ab_combo))
                if idx % 30 == 0 or idx == len(test_rows):
                    print(f"    [abstention {mk}] {idx}/{len(test_rows)} done", flush=True)
            if mk == "gemma4_e2b":
                subprocess.run(["ollama", "stop", "gemma4:e2b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.run(["ollama", "stop", "qwen2.5:7b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        results[mk] = {
            "baseline_prompt_only": _summarize(base_flags),
            "reranker_gate_tau_star": _summarize(tau_flags),
            "two_stage_verifier": _summarize(ver_flags),
            "combo_tau_and_verifier": _summarize(combo_flags),
            "cost_usd": round(cost, 6),
        }
        out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  [done] abstention {mk}: ICH base={results[mk]['baseline_prompt_only']['ich_abstention_recall']['mean']:.3f} -> ver={results[mk]['two_stage_verifier']['ich_abstention_recall']['mean']:.3f} | FAR base={results[mk]['baseline_prompt_only']['false_abstention_ans']['mean']:.3f} -> ver={results[mk]['two_stage_verifier']['false_abstention_ans']['mean']:.3f}", flush=True)

    return results


def main() -> int:
    cache = run_retrieval_and_short_queries()
    cal = calibrate_reranker_threshold_on_dev(cache["dev_rows"])
    print("[m3-b4] Dev reranker calibration:", json.dumps(cal, ensure_ascii=False, indent=2), flush=True)

    # Also compute pure reranker-only test metrics at tau* (model-agnostic pre-gen gate)
    tau_star = cal["selected_tau_dev"]
    abst_models = eval_abstention_models(cache["dev_rows"], cache["test_rows"], tau_star=tau_star)

    summary = {
        "short_query_eval": cache["short_query_eval"],
        "reranker_calibration_dev": cal,
        "abstention_test_posthoc": abst_models,
        "versioning_demo": cache["versioning_demo"],
        "versioning_meta_superseded": sorted(get_superseded_doc_ids()),
    }
    (OUT_DIR / "block4_weak_spots_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[m3-b4] Done -> results/m3_block4/block4_weak_spots_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
