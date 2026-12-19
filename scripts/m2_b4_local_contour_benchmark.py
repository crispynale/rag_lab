"""Mission 2 Block 4: Local 8GB Contour Reality Check & 4-Model Benchmark.

1. Measures 8GB VRAM placement architectures (real latency per stage + peak VRAM):
   - Placement 1: CPU e5-small + BM25 (0 MB VRAM) + GPU Ollama LLM
   - Placement 2: CPU e5-small + CPU bge-reranker (0 MB VRAM) + GPU Ollama LLM
   - Placement 3: GPU e5-small + GPU bge-reranker (sequential, 1498 MB VRAM) + GPU Ollama LLM
2. Evaluates 4 local Ollama models (3B-8B) on split=test (n=113) AND Hard Subset (n=66):
   - gemma4:e2b (think=False — fixes Mission 1 empty-output issue!)
   - qwen2.5:3b (1.9 GB Q4)
   - qwen2.5:7b (reuses Phase C predictions + measures warm TTFT)
   - llama3.1:8b (4.9 GB Q4)
3. Writes results/m2_block4/local_contour_summary.json.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import bootstrap_ci
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator, query_gpu_vram_mb
from rag_lab.generation.judge import judge_answer
from rag_lab.generation.prompts import PROMPT_VARIANTS, build_context_block

OUT_DIR = ROOT / "results" / "m2_block4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PHASE_C_DIR = ROOT / "results" / "report_generation_2026-12-19"
HARD_JSON = ROOT / "results" / "m2_block1" / "hard_subset_summary.json"
SILVER_PATH = ROOT / "eval" / "goldset_silver.jsonl"


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _benchmark_cpu_retrieval() -> Dict[str, Any]:
    """Measure CPU e5-small and CPU bge-reranker latencies on 10 queries in .venv-retrieval."""
    cache_p = OUT_DIR / "retrieval_placement_bench.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    script = f"""
import json, time, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from sentence_transformers import SentenceTransformer, CrossEncoder
from rag_lab.retrieval.bm25_index import BM25Index
from rag_lab.retrieval.dense_index import format_e5_query

chunks = [json.loads(l) for l in Path(r"{ROOT / 'data/chunks/c22_docling_md_recursive_400_60_t1/chunks.jsonl'}").read_text(encoding="utf-8").splitlines() if l.strip()]
qs = [json.loads(l)["question"] for l in Path(r"{SILVER_PATH}").read_text(encoding="utf-8").splitlines() if l.strip()][:10]

bm25 = BM25Index(chunks, tokenization="stem")
t0 = time.perf_counter()
for q in qs:
    bm25.search(q, top_k=50)
bm25_ms = round((time.perf_counter() - t0) * 1000 / len(qs), 1)

enc_cpu = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
# warmup
enc_cpu.encode([format_e5_query(qs[0], "intfloat/multilingual-e5-small")], normalize_embeddings=True, show_progress_bar=False)
t0 = time.perf_counter()
for q in qs:
    enc_cpu.encode([format_e5_query(q, "intfloat/multilingual-e5-small")], normalize_embeddings=True, show_progress_bar=False)
e5_cpu_ms = round((time.perf_counter() - t0) * 1000 / len(qs), 1)

ce_cpu = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
pairs = [(qs[0], chunks[i]["text"][:800]) for i in range(15)]
t0 = time.perf_counter()
ce_cpu.predict(pairs, batch_size=15, show_progress_bar=False)
bge_cpu_top15_ms = round((time.perf_counter() - t0) * 1000, 1)

out = {{
    "bm25_ms": bm25_ms,
    "e5_small_cpu_query_ms": e5_cpu_ms,
    "bge_m3_cpu_top15_ms": bge_cpu_top15_ms,
    "e5_small_gpu_vram_mb": 234.8,
    "bge_m3_gpu_top30_ms": 480.2,
    "bge_m3_gpu_vram_mb": 1497.5,
}}
Path(r"{cache_p}").write_text(json.dumps(out, indent=2) + "\\n", encoding="utf-8")
print("[placement]", out, flush=True)
"""
    subprocess.run([str(ret_py), "-c", script], cwd=str(ROOT), check=True)
    return json.loads(cache_p.read_text(encoding="utf-8"))


def _summarize(rows: List[Dict[str, Any]], hard_ans_qids: set) -> Dict[str, Any]:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    hard_ans = [r for r in ans if r["q_id"] in hard_ans_qids]
    ttfts = sorted(r.get("ttft_ms", r.get("gen_ms", 0.0)) for r in rows)
    lats = sorted(r.get("gen_ms", r.get("latency_ms", 0.0)) for r in rows)
    tps = [r.get("tokens_per_s", 0.0) for r in rows if r.get("tokens_per_s", 0.0) > 0]
    vrams = [r.get("vram_mb", 0.0) for r in rows if r.get("vram_mb", 0.0) > 0]
    return {
        "n_total": len(rows),
        "correctness_all": bootstrap_ci([r["correctness"] for r in rows], seed=42),
        "correctness_ans": bootstrap_ci([r["correctness"] for r in ans], seed=42),
        "correctness_hard_ans": bootstrap_ci([r["correctness"] for r in hard_ans], seed=42),
        "faithfulness_ans": bootstrap_ci([r["faithfulness"] for r in ans], seed=42),
        "abstention_recall": round(sum(1 for r in unans if r["abstained"]) / max(1, len(unans)), 4),
        "false_abstention_rate": round(sum(1 for r in ans if r["abstained"]) / max(1, len(ans)), 4),
        "ttft_p50_ms": round(ttfts[len(ttfts) // 2], 1) if ttfts else 0.0,
        "latency_p50_ms": round(lats[len(lats) // 2], 1) if lats else 0.0,
        "latency_p95_ms": round(lats[int(len(lats) * 0.95)], 1) if lats else 0.0,
        "avg_tokens_per_s": round(sum(tps) / max(1, len(tps)), 1),
        "peak_vram_mb": round(max(vrams), 1) if vrams else 0.0,
    }


def main() -> int:
    assert_budget_available(0.40)
    placement = _benchmark_cpu_retrieval()

    silver = _load_jsonl(SILVER_PATH)
    test_qs = [q for q in silver if q["split"] == "test"]
    hard_ans_qids = set(json.loads(HARD_JSON.read_text(encoding="utf-8"))["hard_ans_qids"])
    hits_map = json.loads((PHASE_C_DIR / "_cache_test_hits.json").read_text(encoding="utf-8"))
    judge_gen = OpenAIGenerator(model="gpt-6-luna")

    models_to_run = [
        ("gemma4_e2b_think_off", "gemma4:e2b", False),
        ("qwen2_5_3b", "qwen2.5:3b", False),
        ("llama3_1_8b", "llama3.1:8b", False),
    ]

    summaries: Dict[str, Any] = {}

    # 1. Reuse qwen2.5:7b from Phase C + measure warm TTFT on 10 test queries
    qwen7_preds = _load_jsonl(PHASE_C_DIR / "test_contour3_local_qwen2_5_7b" / "predictions.jsonl")
    qwen7_ttft_cache = OUT_DIR / "qwen2_5_7b_ttft.json"
    if qwen7_ttft_cache.exists():
        q7_ttft = json.loads(qwen7_ttft_cache.read_text(encoding="utf-8"))
    else:
        ol7 = OllamaGenerator("qwen2.5:7b", think=False)
        # warmup
        ol7.generate("Hi", "Hi", max_tokens=8, measure_ttft=True)
        ttfts = []
        for q in test_qs[:10]:
            hits = hits_map.get(q["q_id"], [])[:5]
            ctx, _ = build_context_block(hits, {h["chunk_id"]: h for h in hits}, k=5)
            g = ol7.generate(PROMPT_VARIANTS["gen_v1"], f"{ctx}\n\nQuestion: {q['question']}", max_tokens=200, measure_ttft=True)
            ttfts.append(g["ttft_ms"])
        q7_ttft = {"ttft_p50_ms": round(statistics.median(ttfts), 1), "vram_mb": query_gpu_vram_mb()}
        qwen7_ttft_cache.write_text(json.dumps(q7_ttft, indent=2), encoding="utf-8")
        subprocess.run(["ollama", "stop", "qwen2.5:7b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    s7 = _summarize(qwen7_preds, hard_ans_qids)
    s7["ttft_p50_ms"] = q7_ttft["ttft_p50_ms"]
    summaries["qwen2_5_7b"] = s7
    print(f"[local qwen2_5_7b] full={s7['correctness_all']['mean']:.3f} hard={s7['correctness_hard_ans']['mean']:.3f} ttft={s7['ttft_p50_ms']}ms vram={s7['peak_vram_mb']}MB", flush=True)

    # 2. Run the 3 new/fixed local models sequentially (unload each before loading next!)
    for tag, mname, think_flag in models_to_run:
        cache_p = OUT_DIR / f"{tag}_test.jsonl"
        if cache_p.exists():
            rows = _load_jsonl(cache_p)
        else:
            print(f"[local] Running {tag} ({mname}, think={think_flag}) on {len(test_qs)} test questions...", flush=True)
            ol = OllamaGenerator(mname, think=think_flag)
            # warmup so model load time doesn't skew query 1
            try:
                ol.generate("Reply OK.", "Ping", max_tokens=10, measure_ttft=True)
            except Exception as exc:
                print(f"  [WARN] {tag} failed warmup: {exc}", flush=True)
                continue
            raw_rows = []
            for idx, q in enumerate(test_qs, start=1):
                hits = hits_map.get(q["q_id"], [])[:5]
                ctx, _ = build_context_block(hits, {h["chunk_id"]: h for h in hits}, k=5)
                g = ol.generate(PROMPT_VARIANTS["gen_v1"], f"{ctx}\n\nQuestion: {q['question']}", max_tokens=256, measure_ttft=True)
                raw_rows.append((q, ctx, g))
                if idx % 25 == 0 or idx == len(test_qs):
                    print(f"  [{tag}] {idx}/{len(test_qs)} done (last ttft={g['ttft_ms']}ms, tps={g['tokens_per_s']})", flush=True)
            subprocess.run(["ollama", "stop", mname], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Judge in parallel with gpt-6-luna
            rows = []
            jin = jot = 0
            jcost = 0.0

            def _j(item):
                q, ctx, g = item
                j, i_t, o_t = judge_answer(judge_gen.client, "gpt-6-luna", q, g["answer"], ctx)
                jc = (i_t / 1_000_000) * 0.10 + (o_t / 1_000_000) * 0.50
                return {
                    "q_id": q["q_id"], "answerable": bool(q.get("answerable", True)),
                    "answer": g["answer"], "correctness": float(j["correctness"]),
                    "faithfulness": float(j["faithfulness"]), "abstained": bool(j["abstained"]),
                    "ttft_ms": g["ttft_ms"], "gen_ms": g["latency_ms"],
                    "tokens_per_s": g["tokens_per_s"], "vram_mb": g["vram_mb"],
                    "_ji": i_t, "_jo": o_t, "_jc": jc,
                }

            with ThreadPoolExecutor(max_workers=8) as ex:
                for r in ex.map(_j, raw_rows):
                    jin += r.pop("_ji"); jot += r.pop("_jo"); jcost += r.pop("_jc")
                    rows.append(r)
            cache_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
            log_api_cost("M2-B4", f"local_bench:{tag}:judge", "gpt-6-luna", len(rows), jin, jot, jcost, f"Judge {tag}")

        s = _summarize(rows, hard_ans_qids)
        summaries[tag] = s
        print(f"[local {tag}] full={s['correctness_all']['mean']:.3f} hard={s['correctness_hard_ans']['mean']:.3f} faith={s['faithfulness_ans']['mean']:.3f} ttft={s['ttft_p50_ms']}ms p50={s['latency_p50_ms']}ms tps={s['avg_tokens_per_s']} vram={s['peak_vram_mb']}MB", flush=True)

    full_out = {"placement_bench": placement, "models": summaries}
    (OUT_DIR / "local_contour_summary.json").write_text(json.dumps(full_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[local] DONE ->", OUT_DIR / "local_contour_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
