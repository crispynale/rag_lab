"""Mission 3 Block 5: Full Kiosk Benchmark (AVARA thesis backend + rag_lab service + Ollama gemma4:e2b + Chrome).

Measures:
  1. Peak & per-step GPU VRAM (nvidia-smi) and process RAM (rag_lab, AVARA backend, Ollama, Chrome).
  2. 30 sequential questions via /ask/stream (SSE, voice_mode=True, local gemma4:e2b): TTFT, total_ms, errors, memory drift.
  3. Edge-TTS first-audio-chunk latency (using Avara_Widget backend .venv edge_tts) -> end-to-end question-to-first-sound.
  4. Fallback measurement: bge-reranker-v2-m3 on CPU for small candidate counts (top_n=5, 8) if VRAM headroom < 700 MB.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
AVARA_MAIN = ROOT.parent / "Avara_Widget"
AVARA_WORKTREE = ROOT.parent / "Avara_Widget-thesis-rag"
OUT_DIR = ROOT / "results" / "m3_block5"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def query_gpu_vram() -> Dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "gpu_name": parts[0],
        "vram_total_mb": int(parts[1]),
        "vram_used_mb": int(parts[2]),
        "vram_free_mb": int(parts[3]),
    }


def query_process_ram_mb() -> Dict[str, float]:
    ps = (
        "Get-Process -ErrorAction SilentlyContinue | "
        "Where-Object { $_.ProcessName -match 'python|ollama|chrome' } | "
        "Group-Object ProcessName | "
        "ForEach-Object { [PSCustomObject]@{Name=$_.Name; MB=[math]::Round(($_.Group | Measure-Object WorkingSet64 -Sum).Sum / 1MB, 1); Count=$_.Count} } | "
        "ConvertTo-Json -Compress"
    )
    raw = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True).strip()
    if not raw:
        return {}
    items = json.loads(raw)
    if isinstance(items, dict):
        items = [items]
    return {it["Name"]: float(it["MB"]) for it in items}


def wait_http(url: str, timeout_s: float = 45.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def measure_edge_tts_ttfa(texts: List[str]) -> Dict[str, Any]:
    avara_py = AVARA_MAIN / "backend" / ".venv" / "Scripts" / "python.exe"
    script = """
import asyncio, json, sys, time, edge_tts

async def run(texts):
    rows = []
    for t in texts:
        t0 = time.perf_counter()
        ttfa = None
        nbytes = 0
        try:
            comm = edge_tts.Communicate(t, voice="ru-RU-SvetlanaNeural")
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    if ttfa is None:
                        ttfa = (time.perf_counter() - t0) * 1000.0
                    nbytes += len(chunk.get("data", b""))
            rows.append({"ok": True, "ttfa_ms": round(ttfa or 0.0, 1), "total_ms": round((time.perf_counter() - t0) * 1000.0, 1), "bytes": nbytes})
        except Exception as e:
            rows.append({"ok": False, "error": str(e)[:120]})
    print(json.dumps(rows))

asyncio.run(run(json.loads(sys.argv[1])))
"""
    raw = subprocess.check_output([str(avara_py), "-c", script, json.dumps(texts, ensure_ascii=False)], text=True).strip()
    rows = json.loads(raw)
    ok_rows = [r for r in rows if r.get("ok") and r.get("ttfa_ms", 0) > 0]
    return {
        "n_samples": len(rows),
        "n_ok": len(ok_rows),
        "ttfa_median_ms": round(statistics.median([r["ttfa_ms"] for r in ok_rows]), 1) if ok_rows else None,
        "ttfa_max_ms": round(max([r["ttfa_ms"] for r in ok_rows]), 1) if ok_rows else None,
        "rows": rows,
    }


def measure_cpu_reranker_fallback() -> Dict[str, Any]:
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    code = """
import json, time
from sentence_transformers import CrossEncoder
ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
q = "Какую долю занятий разрешено пропустить студенту в AITU?"
passages = ["По Академической политике Astana IT University допускается пропуск не более 30% занятий по уважительной причине."] * 10
out = {}
for k in (5, 8):
    pairs = [(q, passages[i]) for i in range(k)]
    _ = ce.predict(pairs[:2])
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = ce.predict(pairs)
        ts.append((time.perf_counter() - t0) * 1000.0)
    out[f"cpu_bge_m3_top{k}_ms"] = round(sum(ts) / len(ts), 1)
print(json.dumps(out))
"""
    raw = subprocess.check_output([str(ret_py), "-c", code], text=True).strip().splitlines()[-1]
    return json.loads(raw)


def main() -> int:
    # Load 30 test questions
    v1 = [json.loads(l) for l in (ROOT / "eval" / "goldset_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [q["question"] for q in v1 if q.get("split") == "test" and q.get("answerable", True)][:30]

    env_rag = os.environ.copy()
    env_rag["RAG_LAB_GENERATOR"] = "ollama:gemma4:e2b"
    env_rag["RAG_LAB_PORT"] = "8090"

    rag_py = ROOT / ".venv" / "Scripts" / "python.exe"
    avara_py = AVARA_MAIN / "backend" / ".venv" / "Scripts" / "python.exe"

    print("[m3-b5] Starting rag_lab service (8090) and AVARA thesis backend (8080)...", flush=True)
    p_rag = subprocess.Popen(
        [str(rag_py), "-m", "uvicorn", "rag_lab.service.app:app", "--host", "127.0.0.1", "--port", "8090"],
        cwd=str(ROOT),
        env=env_rag,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p_avara = subprocess.Popen(
        [str(avara_py), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8080"],
        cwd=str(AVARA_WORKTREE / "backend"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ok_rag = wait_http("http://127.0.0.1:8090/health", 45.0)
        ok_avara = wait_http("http://127.0.0.1:8080/api/settings", 45.0)
        print(f"[m3-b5] Health: rag_lab={ok_rag}, avara_backend={ok_avara}", flush=True)
        if not ok_rag:
            raise RuntimeError("rag_lab service did not start on 8090")

        vram_before = query_gpu_vram()
        ram_before = query_process_ram_mb()

        rows = []
        sample_answers = []
        vram_peak = vram_before["vram_used_mb"]
        vram_min_free = vram_before["vram_free_mb"]

        for idx, qtxt in enumerate(qs, 1):
            payload = json.dumps({
                "query": qtxt,
                "user_role": "staff",
                "voice_mode": True,
                "mode": "local",
                "ollama_model": "gemma4:e2b",
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8090/ask/stream",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            ttft_ms = None
            chunks_txt = []
            err = None
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    for raw_ln in resp:
                        ln = raw_ln.decode("utf-8", errors="ignore").strip()
                        if ln.startswith("data:"):
                            d = ln[5:].strip()
                            if d and d != "[DONE]":
                                try:
                                    obj = json.loads(d)
                                    tok = obj.get("token") or obj.get("delta") or obj.get("answer") or ""
                                except Exception:
                                    tok = d
                                if tok:
                                    if ttft_ms is None:
                                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                                    chunks_txt.append(str(tok))
            except Exception as e:
                err = str(e)[:120]
            total_ms = (time.perf_counter() - t0) * 1000.0
            vg = query_gpu_vram()
            vram_peak = max(vram_peak, vg["vram_used_mb"])
            vram_min_free = min(vram_min_free, vg["vram_free_mb"])
            ans = "".join(chunks_txt).strip()
            if len(sample_answers) < 5 and len(ans) >= 20:
                sample_answers.append(ans[:160])
            rows.append({
                "idx": idx,
                "ok": err is None and len(ans) > 0,
                "ttft_ms": round(ttft_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "vram_used_mb": vg["vram_used_mb"],
                "vram_free_mb": vg["vram_free_mb"],
                "answer_len": len(ans),
                "error": err,
            })
            if idx % 10 == 0 or idx == 1:
                print(f"  [kiosk 30q] {idx}/30 ttft={rows[-1]['ttft_ms']}ms total={rows[-1]['total_ms']}ms vram={vg['vram_used_mb']}/{vg['vram_total_mb']}MB (free={vg['vram_free_mb']}MB)", flush=True)

        vram_after = query_gpu_vram()
        ram_after = query_process_ram_mb()

    finally:
        p_rag.terminate()
        p_avara.terminate()
        try:
            p_rag.wait(timeout=5)
            p_avara.wait(timeout=5)
        except Exception:
            p_rag.kill()
            p_avara.kill()
        subprocess.run(["ollama", "stop", "gemma4:e2b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Edge-TTS first audio latency
    tts_texts = sample_answers or [
        "По Академической политике AITU допускается пропуск не более тридцати процентов занятий.",
        "Предзащита магистерской диссертации проводится за четыре недели до основной защиты.",
        "Подарок необходимо сдать в течение семи календарных дней.",
    ]
    tts_res = measure_edge_tts_ttfa(tts_texts)
    cpu_rerank_res = measure_cpu_reranker_fallback()

    ok_rows = [r for r in rows if r["ok"]]
    ttfts = sorted(r["ttft_ms"] for r in ok_rows)
    totals = sorted(r["total_ms"] for r in ok_rows)
    p50_ttft = round(statistics.median(ttfts), 1) if ttfts else 0.0
    p95_ttft = round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 1) if ttfts else 0.0
    p50_tot = round(statistics.median(totals), 1) if totals else 0.0
    p95_tot = round(totals[min(len(totals) - 1, int(0.95 * len(totals)))], 1) if totals else 0.0

    # Memory drift: Q1..Q5 avg vs Q26..Q30 avg
    vram_start_avg = round(sum(r["vram_used_mb"] for r in rows[:5]) / 5.0, 1)
    vram_end_avg = round(sum(r["vram_used_mb"] for r in rows[-5:]) / 5.0, 1)

    summary = {
        "services_ok": {"rag_lab_8090": ok_rag, "avara_backend_8080": ok_avara},
        "n_questions": len(rows),
        "n_success": len(ok_rows),
        "n_errors": len(rows) - len(ok_rows),
        "vram_total_mb": vram_before["vram_total_mb"],
        "vram_before_mb": vram_before["vram_used_mb"],
        "vram_peak_mb": vram_peak,
        "vram_min_free_mb": vram_min_free,
        "vram_drift_mb": round(vram_end_avg - vram_start_avg, 1),
        "headroom_below_700mb": vram_min_free < 700,
        "ram_before_mb": ram_before,
        "ram_after_mb": ram_after,
        "ttft_p50_ms": p50_ttft,
        "ttft_p95_ms": p95_ttft,
        "total_p50_ms": p50_tot,
        "total_p95_ms": p95_tot,
        "edge_tts": tts_res,
        "estimated_question_to_first_sound_p50_ms": round(p50_ttft + (tts_res.get("ttfa_median_ms") or 0.0), 1),
        "cpu_reranker_fallback": cpu_rerank_res,
        "per_question": rows,
    }
    (OUT_DIR / "kiosk_benchmark_30q.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[m3-b5] SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "per_question"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
