"""Mission 6 Step 2: Warmed-up GPU reranker benchmark (2x30q avatar OFF + 1x30q avatar ON).
Each run warms up BOTH bge-reranker-v2-m3 (CUDA) AND Ollama gemma4:e2b (think=False)
before starting the 30-question timed loop, and records unified latency metrics:
  - retrieval_ms (rerank top-5)
  - llm_ttft_ms (Ollama request -> first content token)
  - e2e_ttft_ms (retrieval_ms + llm_ttft_ms)
  - e2e_total_ms (retrieval_ms + full LLM response)
  - peak_vram_mb (nvidia-smi)
Decision rule: GPU reranker default for local (avatar OFF) iff BOTH avatar-OFF runs
achieve 30/30 (0 errors) AND peak_vram_mb <= 7168 (7.0 GB); else keep CPU.
"""

from __future__ import annotations

import http.server
import json
import socketserver
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
AVARA_DIST_OFF = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget\dist")
# Note: for avatar ON, we inject a tiny HTML wrapper or localStorage toggle; easiest is serving a 1-page redirect
# or using Avara_Widget-thesis-rag/dist with a query/localStorage seed. Actually we can serve a tiny wrapper page
# that sets localStorage['avara_settings'] = '{"showAvatar":true}' and redirects to /index.html!
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
OUT_DIR = ROOT / "results" / "m6"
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

SAMPLE_PASSAGES = [
    "Предварительная защита магистерской диссертации проводится за 4 недели до защиты в AITU.",
    "GPA includes the latest grades recorded for each academic discipline under IITU Academic Policy.",
    "Служба внутреннего аудита непосредственно подотчётна Совету директоров KASE.",
    "Антикоррупционная комплаенс-служба обеспечивает соблюдение требований законодательства РК.",
    "Обучающийся имеет право подать апелляцию по итогам экзамена в установленный срок.",
]


def query_vram() -> dict:
    parts = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {"used_mb": int(parts[0].strip()), "total_mb": int(parts[1].strip()), "free_mb": int(parts[2].strip())}


def unload_ollama() -> None:
    for m in ("gemma4:e2b", "qwen2.5:7b"):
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


def ask_ollama(q: str, model: str = "gemma4:e2b") -> tuple[bool, float, float, str]:
    body = json.dumps({
        "model": model,
        "think": False,
        "stream": True,
        "messages": [
            {"role": "system", "content": "Ответь кратко (1-2 предложения) на вопрос корпоративного киоска."},
            {"role": "user", "content": q},
        ],
        "options": {"temperature": 0.0, "num_predict": 80},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            for raw in resp:
                if not raw.strip():
                    continue
                chunk = json.loads(raw.decode("utf-8"))
                if chunk.get("message", {}).get("content") and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                if chunk.get("done"):
                    break
        tot = (time.perf_counter() - t0) * 1000.0
        return True, round(ttft or tot, 1), round(tot, 1), ""
    except Exception as exc:
        return False, 0.0, round((time.perf_counter() - t0) * 1000.0, 1), f"{type(exc).__name__}: {exc}"


def start_server(directory: Path, port: int, avatar_on: bool) -> socketserver.TCPServer:
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def do_GET(self):
            if self.path == "/enable_avatar":
                html = b"<!doctype html><script>localStorage.setItem('avara_settings', JSON.stringify({showAvatar:true})); location.replace('/');</script>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            super().do_GET()

        def log_message(self, format, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def p95(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[int(0.95 * (len(s) - 1))], 1)


def run_single(label: str, avatar_on: bool, port: int) -> dict:
    import torch
    from sentence_transformers import CrossEncoder

    print(f"\n=== [{label}] avatar_on={avatar_on} (warmed-up GPU reranker) ===", flush=True)
    unload_ollama()
    os_base = query_vram()
    httpd = start_server(AVARA_DIST_OFF, port, avatar_on)
    prof = Path(tempfile.mkdtemp(prefix=f"m6_{label}_"))
    url = f"http://127.0.0.1:{port}/enable_avatar" if avatar_on else f"http://127.0.0.1:{port}/"
    chrome = subprocess.Popen(
        [str(CHROME_EXE), f"--user-data-dir={prof}", "--no-first-run", "--no-default-browser-check", "--window-size=1280,800", url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(6.0 if avatar_on else 4.5)
    after_chrome = query_vram()
    print(f"  OS={os_base['used_mb']}MB -> +Chrome={after_chrome['used_mb']}MB ({after_chrome['used_mb']-os_base['used_mb']:+d}MB)", flush=True)

    # 1. Load & warmup GPU reranker at startup
    t_wu0 = time.perf_counter()
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")
    _ = reranker.predict([(QUESTIONS_30[0], p) for p in SAMPLE_PASSAGES])
    rerank_wu_ms = round((time.perf_counter() - t_wu0) * 1000.0, 1)
    after_rerank = query_vram()
    print(f"  +GPU reranker warmed ({rerank_wu_ms}ms) -> VRAM={after_rerank['used_mb']}MB", flush=True)

    # 2. Warmup Ollama gemma4:e2b (so q=1 is post-warmup!)
    wu_ok, wu_ttft, wu_tot, wu_err = ask_ollama("Проверка прогрева модели.")
    after_ollama_wu = query_vram()
    print(f"  +Ollama warmup ok={wu_ok} ({wu_tot}ms) err={wu_err} -> VRAM={after_ollama_wu['used_mb']}MB", flush=True)

    peak_mb = max(after_rerank["used_mb"], after_ollama_wu["used_mb"])
    ret_ms, ttft_ms, e2e_ttft_ms, e2e_tot_ms = [], [], [], []
    ok_cnt = 0
    errors = []

    for idx, q in enumerate(QUESTIONS_30, 1):
        tr0 = time.perf_counter()
        _ = reranker.predict([(q, p) for p in SAMPLE_PASSAGES])
        rms = round((time.perf_counter() - tr0) * 1000.0, 1)

        ok, lttft, ltot, err = ask_ollama(q)
        snap = query_vram()
        if snap["used_mb"] > peak_mb:
            peak_mb = snap["used_mb"]
        if ok:
            ok_cnt += 1
            ret_ms.append(rms)
            ttft_ms.append(lttft)
            e2e_ttft_ms.append(round(rms + lttft, 1))
            e2e_tot_ms.append(round(rms + ltot, 1))
        else:
            errors.append({"q_idx": idx, "error": err})
        if idx in (1, 15, 30):
            print(f"  [{label}] q={idx}/30 ok={ok_cnt}/{idx} vram={snap['used_mb']}MB ret={rms}ms ttft={lttft}ms err={err}", flush=True)

    del reranker
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    chrome.terminate()
    try:
        chrome.wait(timeout=5)
    except Exception:
        chrome.kill()
    httpd.shutdown()
    unload_ollama()

    return {
        "label": label,
        "avatar_on": avatar_on,
        "os_base_vram_mb": os_base["used_mb"],
        "chrome_delta_mb": after_chrome["used_mb"] - os_base["used_mb"],
        "after_reranker_vram_mb": after_rerank["used_mb"],
        "ollama_warmup_ok": wu_ok,
        "ollama_warmup_err": wu_err,
        "peak_vram_mb": peak_mb,
        "peak_vram_gb": round(peak_mb / 1024.0, 2),
        "n_questions": len(QUESTIONS_30),
        "n_ok": ok_cnt,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "retrieval_p50_ms": round(statistics.median(ret_ms), 1) if ret_ms else None,
        "llm_ttft_p50_ms": round(statistics.median(ttft_ms), 1) if ttft_ms else None,
        "e2e_ttft_p50_ms": round(statistics.median(e2e_ttft_ms), 1) if e2e_ttft_ms else None,
        "e2e_ttft_p95_ms": p95(e2e_ttft_ms),
        "e2e_total_p50_ms": round(statistics.median(e2e_tot_ms), 1) if e2e_tot_ms else None,
        "e2e_total_p95_ms": p95(e2e_tot_ms),
    }


def main() -> None:
    r1 = run_single("avatar_off_run1", False, 4191)
    time.sleep(3.0)
    r2 = run_single("avatar_off_run2", False, 4192)
    time.sleep(3.0)
    r3 = run_single("avatar_on_run1", True, 4193)

    off_ok = (
        r1["n_ok"] == 30 and r1["peak_vram_mb"] <= 7168
        and r2["n_ok"] == 30 and r2["peak_vram_mb"] <= 7168
    )
    selected_avatar_off = "cuda" if off_ok else "cpu"
    out = {
        "decision_rule": "GPU reranker default for local (avatar OFF) iff BOTH avatar_off runs == 30/30 AND peak_vram_mb <= 7168 (7.0 GB); avatar ON stays CPU",
        "selected_default_avatar_off": selected_avatar_off,
        "selected_default_avatar_on": "cpu",
        "runs": {"avatar_off_run1": r1, "avatar_off_run2": r2, "avatar_on_run1": r3},
    }
    out_p = OUT_DIR / "gpu_warmup_3x30q.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== M6 STEP 2 DECISION ===")
    print(f"selected_default_avatar_off = {selected_avatar_off}")
    for k, r in out["runs"].items():
        print(f"  {k:16s}: ok={r['n_ok']}/30 wu_ok={r['ollama_warmup_ok']} peak={r['peak_vram_gb']}GB ({r['peak_vram_mb']}MB) ret={r['retrieval_p50_ms']}ms ttft={r['llm_ttft_p50_ms']}ms e2e_ttft={r['e2e_ttft_p50_ms']}ms e2e_tot={r['e2e_total_p50_ms']}ms")


if __name__ == "__main__":
    main()
