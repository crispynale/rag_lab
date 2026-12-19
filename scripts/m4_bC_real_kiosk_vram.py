"""Mission 4 Block C: Real Full-Stack Kiosk VRAM & Stability Benchmark.

Simultaneously runs:
  1. AVARA thesis backend (Avara_Widget-thesis-rag, port 8080)
  2. rag_lab FastAPI service (port 8090)
  3. Real GPU bge-reranker-v2-m3 + e5-small RetrievalEngine (.venv-retrieval, resident in CUDA VRAM)
  4. Ollama gemma4:e2b (think=False)
  5. Static HTTP server for Avara_Widget/dist (port 4173) + Chrome window actually rendering the 3D avatar!

Measures:
  - Per-stage GPU VRAM delta (baseline -> +Chrome 3D avatar -> +GPU bge-reranker -> +Ollama gemma4:e2b)
  - nvidia-smi --query-compute-apps per-process breakdown & total GPU peak across >= 2 minutes & 30 questions
  - Comparison against 6.6 GB projection and 7.2 GB (7,373 MB) threshold.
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
OUT_DIR = ROOT / "results" / "m4_blockC"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def query_gpu() -> Dict[str, Any]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    apps_raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps = []
    for ln in apps_raw.splitlines():
        if not ln.strip():
            continue
        ps = [x.strip() for x in ln.split(",")]
        if len(ps) >= 3:
            apps.append({"pid": ps[0], "process": ps[1], "vram_mb": ps[2]})
    return {
        "gpu_name": parts[0],
        "vram_total_mb": int(parts[1]),
        "vram_used_mb": int(parts[2]),
        "vram_free_mb": int(parts[3]),
        "compute_apps": apps,
    }


def wait_http(url: str, timeout_s: float = 40.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    # Ensure Ollama models are unloaded for clean baseline
    subprocess.run(["ollama", "stop", "gemma4:e2b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ollama", "stop", "qwen2.5:7b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)

    g_base = query_gpu()
    print(f"[m4-bC] Stage 0 (Baseline OS): {g_base['vram_used_mb']}/{g_base['vram_total_mb']} MB (free={g_base['vram_free_mb']} MB)", flush=True)

    rag_py = ROOT / ".venv" / "Scripts" / "python.exe"
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    avara_py = AVARA_MAIN / "backend" / ".venv" / "Scripts" / "python.exe"
    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

    procs = []
    chrome_profile = Path(os.environ.get("TEMP", "C:\\Temp")) / "avara_kiosk_vram_profile"
    chrome_profile.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Start AVARA thesis backend (8080) + rag_lab service (8090) + static 3D avatar server (4173)
        p_avara = subprocess.Popen(
            [str(avara_py), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8080"],
            cwd=str(AVARA_WORKTREE / "backend"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_avara)

        p_rag = subprocess.Popen(
            [str(rag_py), "-m", "uvicorn", "rag_lab.service.app:app", "--host", "127.0.0.1", "--port", "8090"],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_rag)

        p_web = subprocess.Popen(
            [str(rag_py), "-m", "http.server", "4173", "--bind", "127.0.0.1"],
            cwd=str(AVARA_MAIN / "dist"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_web)

        ok_av = wait_http("http://127.0.0.1:8080/api/settings", 40.0)
        ok_rg = wait_http("http://127.0.0.1:8090/health", 40.0)
        ok_wb = wait_http("http://127.0.0.1:4173/", 15.0)
        print(f"[m4-bC] Services ready: avara={ok_av}, rag_lab={ok_rg}, avatar_web={ok_wb}", flush=True)

        # 2. Launch Chrome with REAL 3D avatar page (http://127.0.0.1:4173/)
        p_chrome = subprocess.Popen(
            [
                str(chrome_exe),
                f"--user-data-dir={chrome_profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "--window-size=1280,800",
                "http://127.0.0.1:4173/",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_chrome)
        time.sleep(8)
        g_avatar = query_gpu()
        avatar_delta = g_avatar["vram_used_mb"] - g_base["vram_used_mb"]
        print(f"[m4-bC] Stage 1 (+Chrome 3D Avatar): {g_avatar['vram_used_mb']}/{g_avatar['vram_total_mb']} MB (delta=+{avatar_delta} MB)", flush=True)

        # 3. Start real GPU RetrievalEngine (e5-small + bge-reranker-v2-m3 on CUDA) as local HTTP worker on 8091
        rerank_worker_code = f"""
import json, sys, yaml
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine

rcfg = yaml.safe_load((Path(r"{ROOT}") / "configs/retrieval/hybrid_rrf_bge.yaml").read_text(encoding="utf-8"))
eng = RetrievalEngine("c22_docling_md_recursive_400_60_t1", rcfg)
_ = eng.search("warmup AITU academic policy", top_k=5)

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        hits, tr = eng.search(body["query"], top_k=5)
        out = json.dumps({{"n": len(hits), "ms": tr.get("total_ms", 0.0)}}).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass

HTTPServer(("127.0.0.1", 8091), H).serve_forever()
"""
        p_rerank = subprocess.Popen(
            [str(ret_py), "-c", rerank_worker_code],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_rerank)
        ok_rr = wait_http("http://127.0.0.1:8091/", 60.0)
        g_rerank = query_gpu()
        rerank_delta = g_rerank["vram_used_mb"] - g_avatar["vram_used_mb"]
        print(f"[m4-bC] Stage 2 (+GPU bge-reranker-v2-m3 ok={ok_rr}): {g_rerank['vram_used_mb']}/{g_rerank['vram_total_mb']} MB (delta=+{rerank_delta} MB)", flush=True)

        # 4. Run 30 consecutive full-stack questions (GPU rerank + Ollama gemma4:e2b SSE) over >= 120 seconds!
        v1 = [json.loads(l) for l in (ROOT / "eval/goldset_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        qs = [q["question"] for q in v1 if q.get("split") == "test" and q.get("answerable", True)][:30]

        t_start = time.perf_counter()
        rows = []
        peak_vram = g_rerank["vram_used_mb"]
        min_free = g_rerank["vram_free_mb"]
        peak_snapshot = g_rerank

        for idx, qtxt in enumerate(qs, 1):
            t0 = time.perf_counter()
            # (a) Real GPU bge-reranker-v2-m3 search
            req_rr = urllib.request.Request(
                "http://127.0.0.1:8091/",
                data=json.dumps({"query": qtxt}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_rr, timeout=30) as rr:
                rr_info = json.loads(rr.read().decode("utf-8"))
            rerank_ms = float(rr_info.get("ms", 0.0))

            # (b) Real rag_lab /ask/stream SSE with Ollama gemma4:e2b (think=False)
            payload = json.dumps({
                "query": qtxt, "user_role": "staff", "voice_mode": True,
                "mode": "local", "ollama_model": "gemma4:e2b",
            }).encode("utf-8")
            req_ask = urllib.request.Request(
                "http://127.0.0.1:8090/ask/stream",
                data=payload, headers={"Content-Type": "application/json"}, method="POST",
            )
            ttft_ms = None
            ans_parts = []
            err = None
            try:
                with urllib.request.urlopen(req_ask, timeout=90) as resp:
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
                                    ans_parts.append(str(tok))
            except Exception as e:
                err = str(e)[:120]

            total_ms = (time.perf_counter() - t0) * 1000.0
            g_now = query_gpu()
            if g_now["vram_used_mb"] > peak_vram:
                peak_vram = g_now["vram_used_mb"]
                peak_snapshot = g_now
            min_free = min(min_free, g_now["vram_free_mb"])

            rows.append({
                "idx": idx, "ok": err is None and len("".join(ans_parts)) > 0,
                "rerank_ms": round(rerank_ms, 1),
                "ttft_ms": round(ttft_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "vram_used_mb": g_now["vram_used_mb"],
                "vram_free_mb": g_now["vram_free_mb"],
                "error": err,
            })
            if idx % 10 == 0 or idx == 1:
                print(f"  [full-stack 30q] {idx}/30 rerank={rerank_ms:.0f}ms ttft={rows[-1]['ttft_ms']:.0f}ms vram={g_now['vram_used_mb']}/{g_now['vram_total_mb']}MB (free={g_now['vram_free_mb']}MB)", flush=True)

        # Ensure >= 120 seconds total sustained run with 3D avatar open
        elapsed_s = time.perf_counter() - t_start
        if elapsed_s < 120.0:
            rem = 120.0 - elapsed_s
            print(f"[m4-bC] Sustaining full stack + 3D avatar for remaining {rem:.1f}s to reach >=120s...", flush=True)
            t_hold = time.perf_counter()
            while time.perf_counter() - t_hold < rem:
                time.sleep(5)
                g_h = query_gpu()
                if g_h["vram_used_mb"] > peak_vram:
                    peak_vram = g_h["vram_used_mb"]
                    peak_snapshot = g_h
                min_free = min(min_free, g_h["vram_free_mb"])
        total_duration_s = round(time.perf_counter() - t_start, 1)

    finally:
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        time.sleep(1)
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass
        subprocess.run(["ollama", "stop", "gemma4:e2b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ok_rows = [r for r in rows if r["ok"]]
    summary = {
        "duration_s": total_duration_s,
        "n_questions": len(rows),
        "n_success": len(ok_rows),
        "n_errors": len(rows) - len(ok_rows),
        "vram_total_mb": g_base["vram_total_mb"],
        "stage0_baseline_os_mb": g_base["vram_used_mb"],
        "stage1_plus_chrome_3d_avatar_mb": g_avatar["vram_used_mb"],
        "chrome_3d_avatar_delta_mb": avatar_delta,
        "stage2_plus_gpu_bge_reranker_mb": g_rerank["vram_used_mb"],
        "gpu_bge_reranker_delta_mb": rerank_delta,
        "peak_vram_mb": peak_vram,
        "peak_vram_gb": round(peak_vram / 1024.0, 2),
        "min_free_vram_mb": min_free,
        "projected_m3_gb": 6.59,
        "exceeds_7_2gb_threshold": peak_vram > 7373,
        "vram_drift_mb": round(sum(r["vram_used_mb"] for r in rows[-5:]) / 5.0 - sum(r["vram_used_mb"] for r in rows[:5]) / 5.0, 1),
        "rerank_p50_ms": round(statistics.median([r["rerank_ms"] for r in ok_rows]), 1) if ok_rows else 0.0,
        "ttft_p50_ms": round(statistics.median([r["ttft_ms"] for r in ok_rows]), 1) if ok_rows else 0.0,
        "ttft_p95_ms": round(sorted(r["ttft_ms"] for r in ok_rows)[min(len(ok_rows)-1, int(0.95*len(ok_rows)))], 1) if ok_rows else 0.0,
        "peak_compute_apps": peak_snapshot.get("compute_apps", []),
        "per_question": rows,
    }
    (OUT_DIR / "real_kiosk_vram_30q.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[m4-bC] SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "per_question"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
