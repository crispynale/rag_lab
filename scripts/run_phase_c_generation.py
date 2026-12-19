"""Phase C (RQ2): Grounded Generation & LLM-as-Judge Evaluation (Cloud vs Hybrid vs Local).

Runs:
  1. Control runs on split=test (OpenAI gpt-6-luna):
     (a) no_context (tests model parametric knowledge -> flags questions answerable without RAG)
     (b) oracle_context (gold quote + surrounding passage -> generation upper bound)
  2. Dev prompt & k selection (STRICTLY on split=dev, n=51):
     - Prompts: gen_v1..gen_v5 at k=5 (using best retrieval config from Phase B)
     - Context depth: k in {3, 5, 8} with best prompt
  3. Final comparison on split=test (n=113) across 3 architectural contours:
     - Contour 1 (Full Cloud): OpenAI file_search snippets + gpt-6-luna
     - Contour 2 (Hybrid): Best local retrieval + gpt-6-luna
     - Contour 3 (Full Local): Best local retrieval + Ollama models (qwen2.5:7b, gemma4:e2b)
  4. Exports eval/judge_audit.csv (40 random judged examples, seed=42) + scripts/compute_judge_agreement.py
  5. Generates results/report_generation_<date>/report.md + PNG charts + paired bootstrap.

Usage:
    .venv\\Scripts\\python.exe scripts/run_phase_c_generation.py --best-ingest <run_id> --best-retrieval <cfg>
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import bootstrap_ci, compare_runs
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator
from rag_lab.generation.judge import compute_programmatic_citation_metrics, judge_answer
from rag_lab.generation.prompts import PROMPT_VARIANTS, build_context_block
from rag_lab.secrets import get_openai_key

EVAL_DIR = ROOT / "eval"
SILVER_PATH = EVAL_DIR / "goldset_silver.jsonl"
PASSAGES_PATH = EVAL_DIR / "passages_index.jsonl"


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _precompute_retrieval_hits(ingest_run: str, ret_cfg: str, split: str, out_json: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Run local retrieval in .venv-retrieval (isolated GPU) so retrieval and Ollama NEVER share VRAM."""
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    script = f"""
import json, yaml, sys
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.evaluate import load_goldset

qs, _, _, _ = load_goldset(Path(r"{SILVER_PATH}"), split="{split}")
rcfg = yaml.safe_load(Path(r"{ROOT / ret_cfg}").read_text(encoding="utf-8"))
eng = RetrievalEngine("{ingest_run}", rcfg)
cby = {{c["chunk_id"]: c for c in eng.chunks}}
out = {{}}
for q in qs:
    hits, tr = eng.search(q["question"], top_k=10)
    out[q["q_id"]] = [
        {{"chunk_id": h["chunk_id"], "doc_id": h["doc_id"], "rank": h["rank"], "score": h["score"],
          "page_start": cby[h["chunk_id"]].get("page_start"), "section_index": cby[h["chunk_id"]].get("section_index"),
          "text": cby[h["chunk_id"]]["text"], "ret_ms": sum(tr["timings_ms"].values())}}
        for h in hits
    ]
Path(r"{out_json}").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
"""
    subprocess.run([str(ret_py), "-c", script], cwd=str(ROOT), check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def _load_file_search_hits(trace_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    if not trace_path.exists():
        return out
    for ln in trace_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        tr = json.loads(ln)
        out[tr["q_id"]] = [
            {
                "chunk_id": f"fs_{tr['q_id']}_{r['rank']:02d}",
                "doc_id": r["doc_id"],
                "rank": r["rank"],
                "score": r["score"],
                "page_start": None,
                "section_index": None,
                "text": r.get("full_text") or r.get("text") or "",
                "ret_ms": float(tr.get("elapsed_ms", 0.0)),
            }
            for r in (tr.get("results") or [])
        ]
    return out


def _evaluate_run(
    run_name: str,
    questions: List[Dict[str, Any]],
    generator,
    prompt_key: str,
    hits_map: Optional[Dict[str, List[Dict[str, Any]]]],
    k: int,
    mode: str,  # "rag" | "no_context" | "oracle"
    passages_map: Dict[str, Dict[str, Any]],
    judge_client,
    judge_model: str,
    out_dir: Path,
    workers: int = 1,
) -> Dict[str, Any]:
    sys_prompt = PROMPT_VARIANTS[prompt_key]
    if mode == "no_context":
        sys_prompt = (
            "Answer the user's question concisely in the same language as the question. "
            "If you do not know the specific internal policy rule, say you do not know."
        )

    rows: List[Dict[str, Any]] = []
    lock = threading.Lock()
    gen_usage = {"in_tok": 0, "out_tok": 0, "cost": 0.0, "calls": 0}
    judge_usage = {"in_tok": 0, "out_tok": 0, "calls": 0}

    def _run_one(q: Dict[str, Any]) -> Dict[str, Any]:
        qid = q["q_id"]
        if mode == "no_context":
            ctx_text = "(no context provided)"
            ctx_items: List[Dict[str, Any]] = []
            ret_ms = 0.0
            user_p = f"Question: {q['question']}"
        elif mode == "oracle":
            p1 = passages_map.get(q.get("source_passage_id") or "")
            p2 = passages_map.get(q.get("source_passage_id_2") or "")
            fake_hits = []
            cby = {}
            for idx_e, ev in enumerate(q.get("evidence") or [], start=1):
                tp = p1 if idx_e == 1 else (p2 or p1)
                txt = tp["text"] if tp else ev.get("quote", "")
                cid = f"oracle_{qid}_{idx_e}"
                cby[cid] = {"chunk_id": cid, "doc_id": ev["doc_id"], "page_start": ev.get("page"), "section_index": ev.get("section_index"), "text": txt}
                fake_hits.append({"chunk_id": cid, "doc_id": ev["doc_id"]})
            ctx_text, ctx_items = build_context_block(fake_hits, cby, k=max(1, len(fake_hits)))
            ret_ms = 0.0
            user_p = f"{ctx_text}\n\nQuestion: {q['question']}"
        else:
            q_hits = (hits_map or {}).get(qid, [])[:k]
            cby = {h["chunk_id"]: h for h in q_hits}
            ctx_text, ctx_items = build_context_block(q_hits, cby, k=k)
            ret_ms = float(q_hits[0].get("ret_ms", 0.0)) if q_hits else 0.0
            user_p = f"{ctx_text}\n\nQuestion: {q['question']}"

        g = generator.generate(sys_prompt, user_p, max_tokens=256)
        with lock:
            gen_usage["in_tok"] += g["input_tokens"]
            gen_usage["out_tok"] += g["output_tokens"]
            gen_usage["cost"] += g["cost_usd"]
            gen_usage["calls"] += 1

        prog = compute_programmatic_citation_metrics(q, g["answer"], ctx_items)
        j, jit, jot = judge_answer(judge_client, judge_model, q, g["answer"], ctx_text)
        with lock:
            judge_usage["in_tok"] += jit
            judge_usage["out_tok"] += jot
            judge_usage["calls"] += 1

        return {
            "q_id": qid,
            "answerable": bool(q.get("answerable", True)),
            "language": q.get("language", ""),
            "question_type": q.get("question_type", ""),
            "question": q["question"],
            "short_answer": q.get("short_answer", ""),
            "generated_answer": g["answer"],
            "context_preview": ctx_text[:900],
            "ret_ms": round(ret_ms, 2),
            "gen_ms": g["latency_ms"],
            "total_ms": round(ret_ms + g["latency_ms"], 2),
            "tokens_per_s": g["tokens_per_s"],
            "vram_mb": g["vram_mb"],
            "input_tokens": g["input_tokens"],
            "output_tokens": g["output_tokens"],
            "cost_usd": g["cost_usd"],
            "context_hit": prog["context_hit"],
            "citation_precision": prog["citation_precision"],
            "citation_coverage": prog["citation_coverage"],
            "correctness": j["correctness"],
            "faithfulness": j["faithfulness"],
            "hallucination": j["hallucination"],
            "abstained": j["abstained"],
            "judge_reason": j["reason"],
        }

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, q) for q in questions]
            for fut in as_completed(futs):
                rows.append(fut.result())
        rows.sort(key=lambda r: r["q_id"])
    else:
        for i, q in enumerate(questions, start=1):
            rows.append(_run_one(q))
            if i % 25 == 0 or i == len(questions):
                print(f"  [{run_name}] {i}/{len(questions)} done", flush=True)

    # Log costs
    if gen_usage["cost"] > 0:
        log_api_cost("C", f"run_phase_c:{run_name}:gen", getattr(generator, "model", "openai"), gen_usage["calls"], gen_usage["in_tok"], gen_usage["out_tok"], gen_usage["cost"], run_name)
    j_cost = (judge_usage["in_tok"] / 1_000_000) * 0.10 + (judge_usage["out_tok"] / 1_000_000) * 0.50
    log_api_cost("C", f"run_phase_c:{run_name}:judge", judge_model, judge_usage["calls"], judge_usage["in_tok"], judge_usage["out_tok"], j_cost, f"judge {run_name}")

    # Aggregate metrics
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    hits_ans = [r for r in ans if r["context_hit"]]
    lats = sorted(r["total_ms"] for r in rows)
    p50 = lats[len(lats) // 2] if lats else 0.0
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
    tps_vals = [r["tokens_per_s"] for r in rows if r["tokens_per_s"] > 0]
    vram_max = max((r["vram_mb"] for r in rows), default=0.0)
    cost_per_1k = round((gen_usage["cost"] / max(1, len(rows))) * 1000.0, 3)

    summary = {
        "run_name": run_name,
        "prompt": prompt_key,
        "k": k,
        "mode": mode,
        "n_total": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "correctness_all": bootstrap_ci([r["correctness"] for r in rows], n_boot=1000, seed=42),
        "correctness_ans": bootstrap_ci([r["correctness"] for r in ans], n_boot=1000, seed=42),
        "faithfulness_ans": bootstrap_ci([r["faithfulness"] for r in ans], n_boot=1000, seed=42),
        "hallucination_rate": round(sum(1 for r in ans if r["hallucination"]) / max(1, len(ans)), 4),
        "citation_precision": round(sum(r["citation_precision"] for r in ans) / max(1, len(ans)), 4),
        "citation_coverage": round(sum(r["citation_coverage"] for r in ans) / max(1, len(ans)), 4),
        "abstention_recall": round(sum(1 for r in unans if r["abstained"]) / max(1, len(unans)), 4),
        "false_abstention_rate": round(sum(1 for r in ans if r["abstained"]) / max(1, len(ans)), 4),
        "context_hit_rate": round(len(hits_ans) / max(1, len(ans)), 4),
        "correct_given_hit": round(sum(r["correctness"] for r in hits_ans) / max(1, len(hits_ans)), 4),
        "latency_p50_ms": round(p50, 1),
        "latency_p95_ms": round(p95, 1),
        "avg_tokens_per_s": round(statistics.mean(tps_vals), 1) if tps_vals else 0.0,
        "peak_vram_mb": round(vram_max, 1),
        "cost_per_1000_q_usd": cost_per_1k,
        "gen_cost_usd": round(gen_usage["cost"], 5),
        "judge_cost_usd": round(j_cost, 5),
    }

    rdir = out_dir / run_name
    rdir.mkdir(parents=True, exist_ok=True)
    with (rdir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (rdir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{run_name}] corr_all={summary['correctness_all']['mean']:.3f} corr_ans={summary['correctness_ans']['mean']:.3f} "
        f"faith={summary['faithfulness_ans']['mean']:.3f} abst_rec={summary['abstention_recall']:.3f} "
        f"p50={summary['latency_p50_ms']:.0f}ms tps={summary['avg_tokens_per_s']:.1f} cost/1k=${cost_per_1k:.2f}",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase C generation & LLM-as-judge experiments")
    parser.add_argument("--best-ingest", default="c22_pymupdf_text_recursive_400_60_t1")
    parser.add_argument("--best-retrieval", default="configs/retrieval/hybrid_rrf_bge.yaml")
    parser.add_argument("--ollama-models", nargs="*", default=["qwen2.5:7b", "gemma4:e2b"])
    args = parser.parse_args()

    assert_budget_available(0.80)
    from openai import OpenAI  # type: ignore

    judge_client = OpenAI(api_key=get_openai_key(), timeout=60)
    judge_model = "gpt-6-luna"
    openai_gen = OpenAIGenerator(model="gpt-6-luna")

    silver = _load_jsonl(SILVER_PATH)
    dev_qs = [q for q in silver if q.get("split") == "dev"]
    test_qs = [q for q in silver if q.get("split") == "test"]
    passages_map = {p["passage_id"]: p for p in _load_jsonl(PASSAGES_PATH)}

    out_dir = ROOT / "results" / f"report_generation_{date.today().isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Precompute retrieval hits for dev & test in isolated GPU subprocess (frees VRAM completely before Ollama!)
    dev_hits = _precompute_retrieval_hits(args.best_ingest, args.best_retrieval, "dev", out_dir / "_cache_dev_hits.json")
    test_hits = _precompute_retrieval_hits(args.best_ingest, args.best_retrieval, "test", out_dir / "_cache_test_hits.json")
    fs_hits = _load_file_search_hits(ROOT / "results" / "silver_test_openai_file_search" / "traces.jsonl")

    all_summaries: Dict[str, Dict[str, Any]] = {}

    # 1. Dev prompt selection (gen_v1..gen_v5 at k=5) + k selection (3, 5, 8)
    print("=== C.1: Dev prompt selection (5 variants at k=5) ===", flush=True)
    dev_prompt_scores = {}
    for pk in ("gen_v1", "gen_v2_concise", "gen_v3_extractive", "gen_v4_strict_abstain", "gen_v5_structured"):
        s = _evaluate_run(f"dev_{pk}_k5", dev_qs, openai_gen, pk, dev_hits, 5, "rag", passages_map, judge_client, judge_model, out_dir, workers=8)
        all_summaries[s["run_name"]] = s
        dev_prompt_scores[pk] = s["correctness_all"]["mean"]
    best_prompt = max(dev_prompt_scores.keys(), key=lambda p: dev_prompt_scores[p])
    print(f"Selected best prompt on dev: {best_prompt} (corr_all={dev_prompt_scores[best_prompt]:.3f})", flush=True)

    dev_k_scores = {5: dev_prompt_scores[best_prompt]}
    for k_val in (3, 8):
        s = _evaluate_run(f"dev_{best_prompt}_k{k_val}", dev_qs, openai_gen, best_prompt, dev_hits, k_val, "rag", passages_map, judge_client, judge_model, out_dir, workers=8)
        all_summaries[s["run_name"]] = s
        dev_k_scores[k_val] = s["correctness_all"]["mean"]
    best_k = max(dev_k_scores.keys(), key=lambda kv: dev_k_scores[kv])
    print(f"Selected best k on dev: k={best_k} (corr_all={dev_k_scores[best_k]:.3f})", flush=True)

    # 2. Mandatory test controls: no_context & oracle_context
    print("=== C.2: Test controls (no_context & oracle_context) ===", flush=True)
    all_summaries["test_ctrl_no_context"] = _evaluate_run("test_ctrl_no_context", test_qs, openai_gen, best_prompt, None, 0, "no_context", passages_map, judge_client, judge_model, out_dir, workers=8)
    all_summaries["test_ctrl_oracle"] = _evaluate_run("test_ctrl_oracle", test_qs, openai_gen, best_prompt, None, 2, "oracle", passages_map, judge_client, judge_model, out_dir, workers=8)

    # 3. Three architectural contours on split=test
    print("=== C.3: Final test comparison (Cloud vs Hybrid vs Local Ollama) ===", flush=True)
    if fs_hits:
        all_summaries["test_contour1_cloud_filesearch"] = _evaluate_run("test_contour1_cloud_filesearch", test_qs, openai_gen, best_prompt, fs_hits, best_k, "rag", passages_map, judge_client, judge_model, out_dir, workers=8)
    all_summaries["test_contour2_hybrid_gpt6luna"] = _evaluate_run("test_contour2_hybrid_gpt6luna", test_qs, openai_gen, best_prompt, test_hits, best_k, "rag", passages_map, judge_client, judge_model, out_dir, workers=8)

    for omod in args.ollama_models:
        slug = omod.replace(":", "_").replace(".", "_")
        try:
            ogen = OllamaGenerator(model=omod)
            # Quick warmup call
            ogen.generate("Reply OK.", "ping", max_tokens=8)
            all_summaries[f"test_contour3_local_{slug}"] = _evaluate_run(
                f"test_contour3_local_{slug}", test_qs, ogen, best_prompt, test_hits, best_k, "rag", passages_map, judge_client, judge_model, out_dir, workers=1
            )
        except Exception as exc:
            print(f"[WARN] Ollama model {omod} failed: {exc}", flush=True)

    # 4. Export eval/judge_audit.csv (40 random judged examples from test_contour2 + local)
    audit_pool = []
    for rname in all_summaries:
        if rname.startswith("test_contour"):
            for rec in _load_jsonl(out_dir / rname / "predictions.jsonl"):
                audit_pool.append({**rec, "run_name": rname})
    rng = random.Random(42)
    sample40 = rng.sample(audit_pool, min(40, len(audit_pool)))
    audit_csv = EVAL_DIR / "judge_audit.csv"
    with audit_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "run_name", "q_id", "answerable", "language", "question", "short_answer",
            "generated_answer", "judge_correctness", "judge_faithfulness", "judge_abstained",
            "judge_reason", "human_correctness", "human_abstained", "human_note",
        ])
        w.writeheader()
        for r in sample40:
            w.writerow({
                "run_name": r["run_name"], "q_id": r["q_id"], "answerable": r["answerable"],
                "language": r["language"], "question": r["question"], "short_answer": r["short_answer"],
                "generated_answer": r["generated_answer"], "judge_correctness": r["correctness"],
                "judge_faithfulness": r["faithfulness"], "judge_abstained": r["abstained"],
                "judge_reason": r["judge_reason"], "human_correctness": "", "human_abstained": "", "human_note": "",
            })

    # Flag parametric-knowledge questions (correct without context on answerable)
    no_ctx_preds = _load_jsonl(out_dir / "test_ctrl_no_context" / "predictions.jsonl")
    param_leak_qids = [r["q_id"] for r in no_ctx_preds if r["answerable"] and r["correctness"] >= 1.0]

    # Paired bootstrap: Hybrid (gpt-6-luna) vs each contour on split=test
    hybrid_pq = _load_jsonl(out_dir / "test_contour2_hybrid_gpt6luna" / "predictions.jsonl")
    boot_cmps = []
    for rname in all_summaries:
        if rname.startswith("test_contour") and rname != "test_contour2_hybrid_gpt6luna":
            other_pq = _load_jsonl(out_dir / rname / "predictions.jsonl")
            cmp = compare_runs(hybrid_pq, other_pq, metric="correctness", n_boot=1000, seed=42)
            boot_cmps.append({"comparison": f"{rname} vs hybrid_gpt6luna", **cmp})

    meta_out = {
        "best_prompt_dev": best_prompt,
        "best_k_dev": best_k,
        "best_ingest": args.best_ingest,
        "best_retrieval": args.best_retrieval,
        "parametric_knowledge_qids": param_leak_qids,
        "paired_bootstrap_vs_hybrid": boot_cmps,
        "summaries": all_summaries,
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write report.md
    md = [
        f"# Отчёт по генерации и оценке ответов (Фаза C / RQ2, {date.today().isoformat()})",
        "",
        f"- **Лучший промпт (подобрано на `dev`):** `{best_prompt}` | **Лучшее `k`:** `{best_k}`",
        f"- **Конфигурация поиска:** `{args.best_ingest}` + `{args.best_retrieval}`",
        f"- **Вопросы, отвеченные без контекста (контроль `no_context`, `correctness=1.0` на `answerable`):** {len(param_leak_qids)} (`{param_leak_qids}`)",
        "",
        "## Сравнение контуров и контролей на `split=test` (`n=113`)",
        "",
        "| Контур / Запуск | Corr (all) [95% CI] | Corr (ans) | Faithfulness | Halluc. | Cit.Prec | Cit.Cov | Abst.Rec | False Abst. | Hit | Corr|Hit | p50 / p95 (ms) | tok/s | VRAM (MB) | $/1000 Q |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rname in sorted(all_summaries.keys()):
        if not rname.startswith("test_"):
            continue
        s = all_summaries[rname]
        ca = s["correctness_all"]
        md.append(
            f"| `{rname}` | {ca['mean']:.3f} [{ca['ci_low']:.3f},{ca['ci_high']:.3f}] | {s['correctness_ans']['mean']:.3f} | "
            f"{s['faithfulness_ans']['mean']:.3f} | {s['hallucination_rate']:.3f} | {s['citation_precision']:.3f} | "
            f"{s['citation_coverage']:.3f} | {s['abstention_recall']:.3f} | {s['false_abstention_rate']:.3f} | "
            f"{s['context_hit_rate']:.3f} | {s['correct_given_hit']:.3f} | {s['latency_p50_ms']:.0f}/{s['latency_p95_ms']:.0f} | "
            f"{s['avg_tokens_per_s']:.1f} | {s['peak_vram_mb']:.0f} | ${s['cost_per_1000_q_usd']:.2f} |"
        )
    if boot_cmps:
        md.extend(["", "## Парный bootstrap на `split=test` (correctness vs `test_contour2_hybrid_gpt6luna`)", "", "| Сравнение | Δ | 95% CI | p-value |", "|---|---:|---:|---:|"])
        for c in boot_cmps:
            md.append(f"| `{c['comparison']}` | {c['diff_mean']:+.4f} | [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] | {c['p_value']:.4f} |")

    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Phase C report written -> {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
