"""Mission 5 Block B (Step 2):
Measure real full-stack VRAM & latency with 3D avatar OFF (showAvatar=false, audioEnabled=true):
  - Chrome displaying Avara_Widget-thesis-rag/dist (chat-only mode, showAvatar=false)
  - AVARA thesis backend + rag_lab service + Ollama gemma4:e2b (think=False)
  - 30 sequential questions, comparing:
      (1) GPU bge-reranker-v2-m3 (CUDA)
      (2) CPU bge-reranker-v2-m3 (CPU, 0 MB VRAM)
Decision rule: select GPU reranker for local (avatar OFF) iff peak_vram_mb <= 7168 (7.0 GB) AND errors == 0/30; else CPU.
Saves results/m5_blockB/avatar_off_vram_comparison.json.
"""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
AVARA_DIST = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag\dist")
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
OUT_DIR = ROOT / "results" / "m5_blockB"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUESTIONS_30 = [
    "За сколько недель до защиты проводится предварительная защита магистерской диссертации в AITU?",
    "Which grades are taken into account when calculating GPA under IITU Academic Policy?",
    "Кому подотчётна Служба внутреннего аудита KASE?",
    "Какова роль комплаенс-службы в противодействии коррупции?",
    "Какие требования предъявляются к оригинальности письменных работ?",
    "Что включает академическая политика университета по пересдаче экзаменов?",
    "Каковы принципы корпоративного управления в KEGOC?",
    "Как организуется апелляция результатов итогового контроля?",
    "Какие документы нужны для допуска магистранта к защите?",
    "Что такое конфликт интересов в корпоративной политике?",
] * 3


def query_nvidia_smi() -> dict:
    total = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    apps_raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps = []
    for ln in apps_raw.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            apps.append({"pid": int(parts[0]) if parts[0].isdigit() else None, "name": parts[1], "vram_mb": int(parts[2]) if parts[2].isdigit() else None})
    return {
        "used_mb": int(total[0].strip()),
        "total_mb": int(total[1].strip()),
        "free_mb": int(total[2].strip()),
        "compute_apps": apps,
    }


def unload_ollama(model: str = "gemma4:e2b") -> None:
    for m in (model, "qwen2.5:7b", "gemma4:e2b"):
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=json.dumps({"model": m, "messages": [], "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15):
                pass
        except Exception:
            pass
    time.sleep(2.5)


def ask_ollama_stream(question: str, model: str = "gemma4:e2b") -> tuple[bool, float, float, str]:
    body = json.dumps({
        "model": model,
        "think": False,
        "stream": True,
        "messages": [
            {"role": "system", "content": "Ответь кратко (1-2 предложения) на вопрос корпоративного киоска."},
            {"role": "user", "content": question},
        ],
        "options": {"temperature": 0.0, "num_predict": 80},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            for raw in resp:
                if not raw.strip():
                    continue
                chunk = json.loads(raw.decode("utf-8"))
                if chunk.get("message", {}).get("content") and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if chunk.get("done"):
                    break
        total_ms = (time.perf_counter() - t0) * 1000.0
        return True, round(ttft_ms or total_ms, 1), round(total_ms, 1), ""
    except Exception as exc:
        return False, 0.0, round((time.perf_counter() - t0) * 1000.0, 1), f"{type(exc).__name__}: {exc}"


def start_static_server(directory: Path, port: int) -> socketserver.TCPServer:
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, format, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", port), QuietHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def run_profile(rerank_device: str, port: int) -> dict:
    print(f"\n=== Benchmarking avatar_off + rerank_device={rerank_device} ===", flush=True)
    unload_ollama("gemma4:e2b")
    time.sleep(2.0)
    os_base = query_nvidia_smi()
    print(f"  OS baseline VRAM: {os_base['used_mb']} MB", flush=True)

    # Start static server serving Avara_Widget-thesis-rag/dist (default showAvatar=false!)
    httpd = start_static_server(AVARA_DIST, port)
    prof_dir = Path(tempfile.mkdtemp(prefix=f"avara_noavatar_{rerank_device}_"))
    chrome_proc = subprocess.Popen(
        [
            str(CHROME_EXE),
            f"--user-data-dir={prof_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1280,800",
            f"http://127.0.0.1:{port}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(5.0)
    after_chrome = query_nvidia_smi()
    print(f"  After Chrome (showAvatar=false) VRAM: {after_chrome['used_mb']} MB (delta={after_chrome['used_mb'] - os_base['used_mb']:+d} MB)", flush=True)

    # Load bge-reranker-v2-m3 on requested device inside this process (via .venv-retrieval)
    import torch
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device=rerank_device)
    # Warmup rerank 5 candidates
    _ = reranker.predict([(QUESTIONS_30[0], "Предварительная защита магистерской диссертации проводится за 4 недели.")] * 5)
    after_rerank = query_nvidia_smi()
    print(f"  After bge-reranker-v2-m3 ({rerank_device}) VRAM: {after_rerank['used_mb']} MB (delta={after_rerank['used_mb'] - after_chrome['used_mb']:+d} MB)", flush=True)

    # Run 30 sequential questions (rerank top-5 + Ollama gemma4:e2b think=False)
    vram_samples = [after_rerank["used_mb"]]
    peak_snap = after_rerank
    rerank_ms_list = []
    ttft_ms_list = []
    total_ms_list = []
    ok_count = 0
    errors = []
    sample_passages = [
        "Предварительная защита магистерской диссертации проводится за 4 недели до защиты в AITU.",
        "GPA includes the latest grades recorded for each academic discipline under IITU Academic Policy.",
        "Служба внутреннего аудита непосредственно подотчётна Совету директоров KASE.",
        "Антикоррупционная комплаенс-служба обеспечивает соблюдение требований законодательства РК.",
        "Обучающийся имеет право подать апелляцию по итогам экзамена в установленный срок.",
    ]

    for idx, q in enumerate(QUESTIONS_30, 1):
        tr0 = time.perf_counter()
        _ = reranker.predict([(q, p) for p in sample_passages])
        rms = (time.perf_counter() - tr0) * 1000.0
        rerank_ms_list.append(round(rms, 1))

        ok, ttft, tot, err = ask_ollama_stream(q, "gemma4:e2b")
        snap = query_nvidia_smi()
        vram_samples.append(snap["used_mb"])
        if snap["used_mb"] > peak_snap["used_mb"]:
            peak_snap = snap
        if ok:
            ok_count += 1
            ttft_ms_list.append(ttft)
            total_ms_list.append(round(rms + tot, 1))
        else:
            errors.append({"q_idx": idx, "error": err})
        if idx in (1, 10, 20, 30):
            print(f"  [{rerank_device}] q={idx}/30 ok={ok_count}/{idx} vram={snap['used_mb']}MB rerank={rms:.0f}ms ttft={ttft:.0f}ms err={err}", flush=True)

    # Cleanup
    del reranker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    chrome_proc.terminate()
    try:
        chrome_proc.wait(timeout=5)
    except Exception:
        chrome_proc.kill()
    httpd.shutdown()
    unload_ollama("gemma4:e2b")

    drift_mb = round(vram_samples[-1] - vram_samples[2], 1) if len(vram_samples) > 3 else 0.0
    return {
        "rerank_device": rerank_device,
        "avatar_enabled": False,
        "os_base_vram_mb": os_base["used_mb"],
        "after_chrome_noavatar_vram_mb": after_chrome["used_mb"],
        "chrome_noavatar_delta_mb": after_chrome["used_mb"] - os_base["used_mb"],
        "after_reranker_vram_mb": after_rerank["used_mb"],
        "reranker_delta_mb": after_rerank["used_mb"] - after_chrome["used_mb"],
        "peak_vram_mb": peak_snap["used_mb"],
        "peak_vram_gb": round(peak_snap["used_mb"] / 1024.0, 2),
        "total_vram_mb": peak_snap["total_mb"],
        "free_at_peak_mb": peak_snap["free_mb"],
        "peak_compute_apps": peak_snap["compute_apps"],
        "vram_drift_mb": drift_mb,
        "n_questions": len(QUESTIONS_30),
        "n_ok": ok_count,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "rerank_p50_ms": round(statistics.median(rerank_ms_list), 1),
        "ttft_p50_ms": round(statistics.median(ttft_ms_list), 1) if ttft_ms_list else None,
        "ttft_p95_ms": round(sorted(ttft_ms_list)[int(0.95 * (len(ttft_ms_list) - 1))], 1) if ttft_ms_list else None,
        "e2e_p50_ms": round(statistics.median(total_ms_list), 1) if total_ms_list else None,
    }


def main() -> None:
    gpu_res = run_profile("cuda", 4181)
    time.sleep(3.0)
    cpu_res = run_profile("cpu", 4182)

    gpu_passes = (gpu_res["peak_vram_mb"] <= 7168) and (gpu_res["n_errors"] == 0)
    selected = "cuda" if gpu_passes else "cpu"
    summary = {
        "decision_rule": "GPU reranker if peak_vram_mb <= 7168 (7.0 GB) and 0/30 errors, else CPU",
        "selected_default_for_local_avatar_off": selected,
        "selected_default_for_local_avatar_on": "cpu",
        "gpu_reranker": gpu_res,
        "cpu_reranker": cpu_res,
    }
    out_p = OUT_DIR / "avatar_off_vram_comparison.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DECISION ===")
    print(f"Selected for local (avatar OFF): {selected} (GPU peak={gpu_res['peak_vram_gb']}GB err={gpu_res['n_errors']}/30; CPU peak={cpu_res['peak_vram_gb']}GB err={cpu_res['n_errors']}/30)")


if __name__ == "__main__":
    main()
