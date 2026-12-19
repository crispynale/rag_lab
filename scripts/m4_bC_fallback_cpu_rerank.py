"""Mission 4 Block C (Part 2): Verify fallback local kiosk configuration:
  - bge-reranker-v2-m3 on CPU (0 MB VRAM, top_n=5)
  - Chrome rendering real 3D AVARA avatar (http://127.0.0.1:4173/)
  - AVARA thesis backend (8080) + rag_lab service (8090)
  - Ollama gemma4:e2b (think=False)
Runs 30 consecutive questions and measures real peak VRAM, latency, and stability.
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

ROOT = Path(__file__).resolve().parent.parent
AVARA_MAIN = ROOT.parent / "Avara_Widget"
AVARA_WORKTREE = ROOT.parent / "Avara_Widget-thesis-rag"
OUT_DIR = ROOT / "results" / "m4_blockC"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def query_gpu():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {"vram_total_mb": int(parts[1]), "vram_used_mb": int(parts[2]), "vram_free_mb": int(parts[3])}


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
    subprocess.run(["ollama", "stop", "gemma4:e2b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    g_base = query_gpu()

    rag_py = ROOT / ".venv" / "Scripts" / "python.exe"
    avara_py = AVARA_MAIN / "backend" / ".venv" / "Scripts" / "python.exe"
    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    chrome_profile = Path(os.environ.get("TEMP", "C:\\Temp")) / "avara_kiosk_vram_profile2"
    chrome_profile.mkdir(parents=True, exist_ok=True)

    procs = []
    try:
        p_avara = subprocess.Popen(
            [str(avara_py), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8080"],
            cwd=str(AVARA_WORKTREE / "backend"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        p_rag = subprocess.Popen(
            [str(rag_py), "-m", "uvicorn", "rag_lab.service.app:app", "--host", "127.0.0.1", "--port", "8090"],
            cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        p_web = subprocess.Popen(
            [str(rag_py), "-m", "http.server", "4173", "--bind", "127.0.0.1"],
            cwd=str(AVARA_MAIN / "dist"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.extend([p_avara, p_rag, p_web])
        wait_http("http://127.0.0.1:8080/api/settings", 40.0)
        wait_http("http://127.0.0.1:8090/health", 40.0)
        wait_http("http://127.0.0.1:4173/", 15.0)

        p_chrome = subprocess.Popen(
            [
                str(chrome_exe), f"--user-data-dir={chrome_profile}",
                "--no-first-run", "--no-default-browser-check", "--window-size=1280,800",
                "http://127.0.0.1:4173/",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_chrome)
        time.sleep(8)
        g_avatar = query_gpu()
        print(f"[m4-bC-fb] Baseline={g_base['vram_used_mb']}MB -> +Chrome 3D Avatar={g_avatar['vram_used_mb']}MB", flush=True)

        v1 = [json.loads(l) for l in (ROOT / "eval/goldset_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        qs = [q["question"] for q in v1 if q.get("split") == "test" and q.get("answerable", True)][:30]

        rows = []
        peak_vram = g_avatar["vram_used_mb"]
        min_free = g_avatar["vram_free_mb"]
        for idx, qtxt in enumerate(qs, 1):
            t0 = time.perf_counter()
            payload = json.dumps({
                "query": qtxt, "user_role": "staff", "voice_mode": True,
                "mode": "local", "ollama_model": "gemma4:e2b",
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8090/ask/stream",
                data=payload, headers={"Content-Type": "application/json"}, method="POST",
            )
            ttft_ms = None
            ans_parts = []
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
                                    ans_parts.append(str(tok))
            except Exception as e:
                err = str(e)[:120]
            total_ms = (time.perf_counter() - t0) * 1000.0
            g_now = query_gpu()
            peak_vram = max(peak_vram, g_now["vram_used_mb"])
            min_free = min(min_free, g_now["vram_free_mb"])
            rows.append({
                "idx": idx, "ok": err is None and len("".join(ans_parts)) > 0,
                "ttft_ms": round(ttft_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
                "vram_used_mb": g_now["vram_used_mb"],
                "vram_free_mb": g_now["vram_free_mb"],
                "error": err,
            })
            if idx % 10 == 0 or idx == 1:
                print(f"  [fallback 30q] {idx}/30 ok={rows[-1]['ok']} ttft={rows[-1]['ttft_ms']:.0f}ms vram={g_now['vram_used_mb']}/{g_now['vram_total_mb']}MB (free={g_now['vram_free_mb']}MB)", flush=True)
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
        "config": "fallback_cpu_reranker_plus_chrome_3d_avatar_plus_gemma4_e2b",
        "n_questions": len(rows),
        "n_success": len(ok_rows),
        "n_errors": len(rows) - len(ok_rows),
        "vram_total_mb": g_base["vram_total_mb"],
        "stage0_baseline_os_mb": g_base["vram_used_mb"],
        "stage1_plus_chrome_3d_avatar_mb": g_avatar["vram_used_mb"],
        "peak_vram_mb": peak_vram,
        "peak_vram_gb": round(peak_vram / 1024.0, 2),
        "min_free_vram_mb": min_free,
        "exceeds_7_2gb_threshold": peak_vram > 7373,
        "vram_drift_mb": round(sum(r["vram_used_mb"] for r in rows[-5:]) / 5.0 - sum(r["vram_used_mb"] for r in rows[:5]) / 5.0, 1),
        "ttft_p50_ms": round(statistics.median([r["ttft_ms"] for r in ok_rows]), 1) if ok_rows else 0.0,
        "ttft_p95_ms": round(sorted(r["ttft_ms"] for r in ok_rows)[min(len(ok_rows)-1, int(0.95*len(ok_rows)))], 1) if ok_rows else 0.0,
        "cpu_bge_m3_top5_ms_from_m3": 1182.8,
        "estimated_total_ttft_with_cpu_rerank_ms": round((statistics.median([r["ttft_ms"] for r in ok_rows]) if ok_rows else 0.0) + 1182.8, 1),
    }
    (OUT_DIR / "fallback_cpu_rerank_30q.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[m4-bC-fb] SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
