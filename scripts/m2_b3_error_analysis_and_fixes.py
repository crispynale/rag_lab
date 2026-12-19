"""Mission 2 Block 3: Error Taxonomy (retrieval & generation) + Targeted Fixes + Voice Kiosk Mode.

1. Error Taxonomy:
   - Analyzes retrieval misses (docling_t1_rrf_bge on test + perturbed_100) and generation errors
     (C2 Hybrid & C3 Local qwen2.5:7b from Phase C, >=40 cases).
   - Classifies each failure into a clean taxonomy with concrete examples.
2. Targeted Retrieval Improvements (dev -> post-hoc test):
   - Fix A: enhance_query_fast (translit recovery + domain acronym expansion, ~0.05 ms) on perturbed_100 & dev/test.
   - Fix B: bilingual_query_expansion (gpt-6-luna appends RU/EN parallel query) on dev -> post-hoc test (cross_lingual & full).
3. Voice Kiosk Generation Mode (gen_voice_kiosk):
   - Evaluates on split=test (n=113) vs gen_v1: correctness, faithfulness, abstention, markdown/citation cleanliness,
     and sentence length <=180 chars (AVARA Edge-TTS chunking constraint).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import bootstrap_ci
from rag_lab.generation.generators import OpenAIGenerator
from rag_lab.generation.judge import judge_answer
from rag_lab.generation.prompts import PROMPT_VARIANTS, build_context_block
from rag_lab.retrieval.query_enhancer import enhance_query_fast

OUT_DIR = ROOT / "results" / "m2_block3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PHASE_C_DIR = ROOT / "results" / "report_generation_2026-12-19"
SILVER_PATH = ROOT / "eval" / "goldset_silver.jsonl"
PERT_PATH = ROOT / "eval" / "goldset_perturbed_100.jsonl"


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _classify_gen_error(rec: Dict[str, Any]) -> str:
    if not rec["answerable"] and not rec["abstained"]:
        return "unanswerable_hallucinated"
    if not rec.get("context_hit", False):
        qt = rec.get("question_type", "")
        if qt == "cross_lingual":
            return "retrieval_miss_cross_lingual"
        if qt == "table_lookup":
            return "retrieval_miss_table"
        if qt == "multi_section":
            return "retrieval_miss_multi_section"
        return "retrieval_miss_other"
    if rec.get("abstained", False):
        return "false_abstention_despite_hit"
    if rec.get("hallucination", False):
        return "hallucination_despite_hit"
    if rec.get("correctness", 0.0) == 0.5:
        return "partial_or_incomplete_extraction"
    return "wrong_extraction_despite_hit"


def main() -> int:
    assert_budget_available(0.45)
    silver = _load_jsonl(SILVER_PATH)
    dev_qs = [q for q in silver if q["split"] == "dev" and q.get("answerable", True) and q.get("evidence")]
    test_qs = [q for q in silver if q["split"] == "test"]
    test_ans = [q for q in test_qs if q.get("answerable", True) and q.get("evidence")]

    # --- 1. Generation Error Taxonomy (C2 Hybrid + C3 Local qwen2.5:7b) ---
    gen_errors: List[Dict[str, Any]] = []
    for cname in ("test_contour2_hybrid_gpt6luna", "test_contour3_local_qwen2_5_7b"):
        for r in _load_jsonl(PHASE_C_DIR / cname / "predictions.jsonl"):
            if float(r.get("correctness", 1.0)) < 1.0:
                cat = _classify_gen_error(r)
                gen_errors.append({
                    "contour": cname, "q_id": r["q_id"], "category": cat,
                    "question_type": r.get("question_type"), "language": r.get("language"),
                    "context_hit": r.get("context_hit"), "correctness": r.get("correctness"),
                    "question": r["question"][:140], "judge_reason": r.get("judge_reason", "")[:160],
                })
    gen_tax_counts = dict(Counter(e["category"] for e in gen_errors))
    gen_tax_by_contour = {
        c: dict(Counter(e["category"] for e in gen_errors if e["contour"] == c))
        for c in ("test_contour2_hybrid_gpt6luna", "test_contour3_local_qwen2_5_7b")
    }
    print(f"[taxonomy] Collected {len(gen_errors)} generation errors across C2+C3: {gen_tax_counts}", flush=True)

    # --- 2. Bilingual query expansion cache for dev + test ---
    gen = OpenAIGenerator(model="gpt-6-luna")
    biling_cache = OUT_DIR / "bilingual_queries.json"
    if biling_cache.exists():
        biling_map = json.loads(biling_cache.read_text(encoding="utf-8"))
    else:
        all_eval_qs = dev_qs + test_ans
        print(f"[fix-B] Generating bilingual RU/EN expansions for {len(all_eval_qs)} dev+test queries...", flush=True)
        biling_map = {}
        tin = tout = calls = 0
        cost = 0.0

        def _tr(q: Dict[str, Any]) -> Tuple[str, str, int, int, float]:
            target_lang = "English" if q["language"] == "ru" else "Russian"
            g = gen.generate(
                f"Translate this corporate policy question into {target_lang}, keeping organization names exact. Output ONLY the translation.",
                q["question"],
                max_tokens=120,
            )
            return q["q_id"], f"{q['question']} | {(g['answer'] or '').strip()}", g["input_tokens"], g["output_tokens"], g["cost_usd"]

        with ThreadPoolExecutor(max_workers=8) as ex:
            for qid, bq, i_t, o_t, c_u in ex.map(_tr, all_eval_qs):
                biling_map[qid] = bq; tin += i_t; tout += o_t; cost += c_u; calls += 1
        biling_cache.write_text(json.dumps(biling_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log_api_cost("M2-B3", "bilingual_query_expansion", "gpt-6-luna", calls, tin, tout, cost, "Bilingual RU/EN query expansion dev+test")

    # --- 3. Run Retrieval Error Taxonomy + Fix A (fast) + Fix B (bilingual) in .venv-retrieval ---
    if not (OUT_DIR / "retrieval_fixes_results.json").exists():
        subprocess.run(["ollama", "stop", "qwen2.5:7b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
        ret_script = f"""
import json, yaml, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.retrieval.query_enhancer import enhance_query_fast
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import bootstrap_ci

silver = [json.loads(l) for l in Path(r"{SILVER_PATH}").read_text(encoding="utf-8").splitlines() if l.strip()]
dev_qs = [q for q in silver if q["split"] == "dev" and q.get("answerable", True) and q.get("evidence")]
test_qs = [q for q in silver if q["split"] == "test" and q.get("answerable", True) and q.get("evidence")]
pert = [json.loads(l) for l in Path(r"{PERT_PATH}").read_text(encoding="utf-8").splitlines() if l.strip()]
biling = json.loads(Path(r"{biling_cache}").read_text(encoding="utf-8"))

rcfg = yaml.safe_load(Path(r"{ROOT / 'configs/retrieval/hybrid_rrf_bge.yaml'}").read_text(encoding="utf-8"))
eng = RetrievalEngine("c22_docling_md_recursive_400_60_t1", rcfg)
cby = {{c["chunk_id"]: c for c in eng.chunks}}

def eval_qlist(qs, q_fn):
    r5s, mrrs = [], []
    by_type = {{}}
    misses = []
    for q in qs:
        qtxt = q_fn(q)
        hits, _ = eng.search(qtxt, top_k=10)
        evs = list(q.get("evidence") or []) + list(q.get("alt_evidence") or [])
        fr = None
        for h in hits:
            if any(chunk_matches_evidence(cby[h["chunk_id"]], e) for e in evs):
                fr = h["rank"]
                break
        r5 = 1.0 if (fr is not None and fr <= 5) else 0.0
        mrr = (1.0 / fr) if (fr is not None and fr <= 10) else 0.0
        r5s.append(r5); mrrs.append(mrr)
        key_t = q.get("perturbation_type") or q.get("question_type") or "other"
        by_type.setdefault(key_t, []).append(r5)
        if r5 == 0.0:
            misses.append({{"q_id": q["q_id"], "type": key_t, "lang": q.get("language"), "question": qtxt[:130], "top1_doc": hits[0]["doc_id"] if hits else None, "expected_doc": evs[0]["doc_id"]}})
    return {{
        "n": len(qs),
        "recall@5": bootstrap_ci(r5s, seed=42),
        "mrr@10": bootstrap_ci(mrrs, seed=42),
        "by_type": {{k: {{"n": len(v), "recall@5": round(sum(v)/len(v), 4)}} for k, v in sorted(by_type.items())}},
        "misses": misses,
    }}

res = {{
    "pert_baseline": eval_qlist(pert, lambda q: q["question"]),
    "pert_fixA_fast_enhancer": eval_qlist(pert, lambda q: enhance_query_fast(q["question"])),
    "dev_baseline": eval_qlist(dev_qs, lambda q: q["question"]),
    "dev_fixA_fast_enhancer": eval_qlist(dev_qs, lambda q: enhance_query_fast(q["question"])),
    "dev_fixB_bilingual": eval_qlist(dev_qs, lambda q: biling[q["q_id"]]),
    "test_baseline": eval_qlist(test_qs, lambda q: q["question"]),
    "test_fixA_fast_enhancer_posthoc": eval_qlist(test_qs, lambda q: enhance_query_fast(q["question"])),
    "test_fixB_bilingual_posthoc": eval_qlist(test_qs, lambda q: biling[q["q_id"]]),
}}
for k, v in res.items():
    print(f"[ret {{k}}] R@5={{v['recall@5']['mean']:.3f}} [{{v['recall@5']['ci_low']:.3f}},{{v['recall@5']['ci_high']:.3f}}] MRR={{v['mrr@10']['mean']:.3f}} misses={{len(v['misses'])}}", flush=True)

Path(r"{OUT_DIR / 'retrieval_fixes_results.json'}").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
"""
        subprocess.run([str(ret_py), "-c", ret_script], cwd=str(ROOT), check=True)

    # --- 4. Voice Kiosk Mode (gen_voice_kiosk) on split=test (n=113) ---
    voice_cache = OUT_DIR / "voice_kiosk_test.jsonl"
    if voice_cache.exists():
        voice_rows = _load_jsonl(voice_cache)
    else:
        print(f"[voice-kiosk] Evaluating gen_voice_kiosk on {len(test_qs)} test questions...", flush=True)
        # Reuse precomputed test retrieval hits from Phase C!
        hits_map = json.loads((PHASE_C_DIR / "_cache_test_hits.json").read_text(encoding="utf-8"))
        voice_rows = []
        gin = gout = jin = jot = 0
        gcost = jcost = 0.0

        def _run_voice(q: Dict[str, Any]) -> Dict[str, Any]:
            hits = hits_map.get(q["q_id"], [])[:5]
            cby = {h["chunk_id"]: h for h in hits}
            ctx, _ = build_context_block(hits, cby, k=5)
            g = gen.generate(PROMPT_VARIANTS["gen_voice_kiosk"], f"{ctx}\n\nQuestion: {q['question']}", max_tokens=200)
            ans = g["answer"]
            j, j_it, j_ot = judge_answer(gen.client, "gpt-6-luna", q, ans, ctx)
            jc = (j_it / 1_000_000) * 0.10 + (j_ot / 1_000_000) * 0.50
            has_md = bool(re.search(r"(?:\*\*|##|\[C\d+\]|^\s*[-*]\s)", ans, re.M))
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ans) if s.strip()]
            max_sent_len = max((len(s) for s in sents), default=0)
            return {
                "q_id": q["q_id"], "answerable": bool(q.get("answerable", True)),
                "answer": ans, "correctness": float(j["correctness"]),
                "faithfulness": float(j["faithfulness"]), "abstained": bool(j["abstained"]),
                "has_md_or_cite": has_md, "max_sent_len": max_sent_len, "fits_tts_180": max_sent_len <= 180,
                "lat_ms": g["latency_ms"],
                "_gi": g["input_tokens"], "_go": g["output_tokens"], "_gc": g["cost_usd"],
                "_ji": j_it, "_jo": j_ot, "_jc": jc,
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            for r in ex.map(_run_voice, test_qs):
                gin += r.pop("_gi"); gout += r.pop("_go"); gcost += r.pop("_gc")
                jin += r.pop("_ji"); jot += r.pop("_jo"); jcost += r.pop("_jc")
                voice_rows.append(r)
        voice_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in voice_rows) + "\n", encoding="utf-8")
        log_api_cost("M2-B3", "voice_kiosk:gen", "gpt-6-luna", len(voice_rows), gin, gout, gcost, "Voice kiosk mode test")
        log_api_cost("M2-B3", "voice_kiosk:judge", "gpt-6-luna", len(voice_rows), jin, jot, jcost, "Voice kiosk judge test")

    v_ans = [r for r in voice_rows if r["answerable"]]
    v_unans = [r for r in voice_rows if not r["answerable"]]
    voice_summary = {
        "n": len(voice_rows),
        "correctness_all": bootstrap_ci([r["correctness"] for r in voice_rows], seed=42),
        "correctness_ans": bootstrap_ci([r["correctness"] for r in v_ans], seed=42),
        "faithfulness_ans": bootstrap_ci([r["faithfulness"] for r in v_ans], seed=42),
        "abstention_recall": round(sum(1 for r in v_unans if r["abstained"]) / max(1, len(v_unans)), 4),
        "clean_no_md_or_cite_rate": round(sum(1 for r in voice_rows if not r["has_md_or_cite"]) / len(voice_rows), 4),
        "fits_tts_180_rate": round(sum(1 for r in voice_rows if r["fits_tts_180"]) / len(voice_rows), 4),
        "avg_max_sent_len": round(sum(r["max_sent_len"] for r in voice_rows) / len(voice_rows), 1),
        "median_ms": round(sorted(r["lat_ms"] for r in voice_rows)[len(voice_rows) // 2], 1),
    }

    summary = {
        "gen_error_count": len(gen_errors),
        "gen_error_taxonomy": gen_tax_counts,
        "gen_error_taxonomy_by_contour": gen_tax_by_contour,
        "gen_error_samples": gen_errors[:20],
        "voice_kiosk_summary": voice_summary,
    }
    (OUT_DIR / "block3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[voice-kiosk] SUMMARY:", json.dumps(voice_summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
