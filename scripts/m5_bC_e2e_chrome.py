"""Mission 5 Block C: Automated End-to-End Chrome UI verification via Chrome DevTools Protocol (CDP).
Starts rag_lab service (8090), AVARA thesis backend (8080), static AVARA dist widget server (4185),
and launches system Chrome with a clean temp profile + --load-extension=<dist-extension> + --remote-debugging-port=9229.

Verifies and captures PNG screenshots + DOM dumps into docs/e2e/:
  1. e2e_01_widget_defaults: fresh profile -> showAvatar=false (no WebGL canvas, avatar-widget--no-avatar), audioEnabled=true ('Выключить голос')
  2. e2e_02_ru_question: Russian question on rag_lab UI -> grounded answer + aitu_master_thesis_grading_ru source
  3. e2e_03_en_question: English question on rag_lab UI -> grounded answer + iitu_academic_policy_en source
  4. e2e_04_rbac_public_deny: role=public asking HR policy -> ОТКАЗ, 0 HR chunks
  5. e2e_05_rbac_hr_allow: role=hr asking HR policy -> ОТВЕТ + aitu_hr_policy_ru source
  6. e2e_06_ooc_refusal: out-of-corpus question -> ОТКАЗ
  7. e2e_07_defense_tts_badge: simulated stalled TTS in browser test tab (zero production TTS edits) -> text renders immediately, after 5s badge shows 'озвучка недоступна'
"""

from __future__ import annotations

import asyncio
import base64
import http.server
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
AVARA_THESIS = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag")
AVARA_EXT = AVARA_THESIS / "dist-extension"
AVARA_DIST = AVARA_THESIS / "dist"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
RAG_PY = ROOT / ".venv" / "Scripts" / "python.exe"
AVARA_PY = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget\backend\.venv\Scripts\python.exe")

E2E_DIR = ROOT / "docs" / "e2e"
E2E_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = ROOT / "results" / "m5_blockC" / "e2e_results.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def wait_http(url: str, timeout_s: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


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


class CDPClient:
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.ws = None
        self._id = 0

    async def __aenter__(self):
        self.ws = await websockets.connect(self.ws_url, max_size=20 * 1024 * 1024)
        await self.send("Page.enable")
        await self.send("Runtime.enable")
        return self

    async def __aexit__(self, *args):
        if self.ws:
            await self.ws.close()

    async def send(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        cid = self._id
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            raw = await self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP error {method}: {msg['error']}")
                return msg.get("result", {})

    async def navigate(self, url: str, wait_s: float = 2.5) -> None:
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(wait_s)

    async def eval_js(self, expr: str):
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return res.get("result", {}).get("value")

    async def screenshot(self, path: Path) -> None:
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        path.write_bytes(base64.b64decode(res["data"]))


async def run_scenarios(cdp_port: int, widget_port: int) -> list[dict]:
    # Find page target
    targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=10).read().decode("utf-8"))
    page_target = next((t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
    if not page_target:
        raise RuntimeError(f"No CDP page target found: {targets}")

    results = []
    async with CDPClient(page_target["webSocketDebuggerUrl"]) as cdp:
        # 1. Widget defaults check (fresh profile -> showAvatar=false, audioEnabled=true)
        await cdp.navigate(f"http://127.0.0.1:{widget_port}/", wait_s=3.5)
        dom1 = await cdp.eval_js("""(() => {
            const widget = document.querySelector('.avatar-widget');
            const canvas = document.querySelector('canvas');
            const audioBtn = document.querySelector('button[title="Выключить голос"], button[title="Включить голос"]');
            return {
                has_widget: Boolean(widget),
                no_avatar_class: widget ? widget.className.includes('avatar-widget--no-avatar') : false,
                canvas_count: document.querySelectorAll('canvas').length,
                audio_btn_title: audioBtn ? audioBtn.getAttribute('title') : null,
                body_text_sample: (document.body.innerText || '').slice(0, 300)
            };
        })()""")
        await cdp.screenshot(E2E_DIR / "e2e_01_widget_defaults.png")
        (E2E_DIR / "e2e_01_widget_defaults.json").write_text(json.dumps(dom1, ensure_ascii=False, indent=2), encoding="utf-8")
        ok1 = bool(dom1["has_widget"] and dom1["no_avatar_class"] and dom1["canvas_count"] == 0 and dom1["audio_btn_title"] == "Выключить голос")
        results.append({"id": "S1_widget_defaults", "passed": ok1, "details": dom1, "screenshot": "docs/e2e/e2e_01_widget_defaults.png"})

        # Helper to run a query on rag_lab UI (http://127.0.0.1:8090/)
        async def run_rag_ui(role: str, mode: str, query: str, voice_mode: bool = False, stall_tts: bool = False):
            await cdp.navigate("http://127.0.0.1:8090/", wait_s=2.0)
            if stall_tts:
                await cdp.eval_js("""(() => {
                    window.speechSynthesis.cancel = () => {};
                    window.speechSynthesis.speak = (utter) => { /* deliberately never fires onstart to simulate TTS stall */ };
                    return true;
                })()""")
            await cdp.eval_js(f"""(() => {{
                document.getElementById('role').value = {json.dumps(role)};
                document.getElementById('mode').value = {json.dumps(mode)};
                document.getElementById('ollamaModel').value = 'gemma4:e2b';
                document.getElementById('voiceMode').checked = {str(voice_mode).lower()};
                document.getElementById('defenseMode').checked = true;
                document.getElementById('query').value = {json.dumps(query)};
                runAsk();
                return true;
            }})()""")
            # Wait until answerBox != 'Генерация ответа...'
            for _ in range(60):
                await asyncio.sleep(0.5)
                st = await cdp.eval_js("document.getElementById('answerBox').textContent")
                if st and st != "Генерация ответа...":
                    break
            if stall_tts:
                # Immediately capture text presence, then wait 5.5s for Defense Mode 5s timeout badge
                immediate_text = await cdp.eval_js("document.getElementById('answerBox').textContent")
                await asyncio.sleep(5.5)
                dom = await cdp.eval_js("""(() => ({
                    answer: document.getElementById('answerBox').textContent,
                    meta: document.getElementById('metaRow').innerText,
                    tts_badge: document.getElementById('ttsStatusBadge').textContent,
                    tts_badge_visible: document.getElementById('ttsStatusBadge').style.display !== 'none',
                    hits_head: Array.from(document.querySelectorAll('.hit-head')).map(e => e.innerText)
                }))()""")
                dom["immediate_text_rendered"] = bool(immediate_text and immediate_text != "Генерация ответа...")
                return dom
            return await cdp.eval_js("""(() => ({
                status_badge: document.getElementById('statusBadge').textContent,
                answer: document.getElementById('answerBox').textContent,
                meta: document.getElementById('metaRow').innerText,
                hits_head: Array.from(document.querySelectorAll('.hit-head')).map(e => e.innerText)
            }))()""")

        # 2. RU question (hybrid)
        d2 = await run_rag_ui("public", "hybrid", "За сколько недель до защиты проводится предварительная защита магистерской диссертации в AITU?")
        await cdp.screenshot(E2E_DIR / "e2e_02_ru_question.png")
        (E2E_DIR / "e2e_02_ru_question.json").write_text(json.dumps(d2, ensure_ascii=False, indent=2), encoding="utf-8")
        ok2 = ("4" in d2["answer"]) and any("aitu_master_thesis_grading_ru" in h for h in d2["hits_head"])
        results.append({"id": "S2_ru_question", "passed": ok2, "details": d2, "screenshot": "docs/e2e/e2e_02_ru_question.png"})

        # 3. EN question (hybrid)
        d3 = await run_rag_ui("public", "hybrid", "Which grades are taken into account when calculating GPA under IITU Academic Policy?")
        await cdp.screenshot(E2E_DIR / "e2e_03_en_question.png")
        (E2E_DIR / "e2e_03_en_question.json").write_text(json.dumps(d3, ensure_ascii=False, indent=2), encoding="utf-8")
        ok3 = ("GPA" in d3["answer"] or "grade" in d3["answer"].lower()) and any("iitu_academic_policy_en" in h for h in d3["hits_head"])
        results.append({"id": "S3_en_question", "passed": ok3, "details": d3, "screenshot": "docs/e2e/e2e_03_en_question.png"})

        # 4. RBAC public -> HR DENY
        d4 = await run_rag_ui("public", "hybrid", "Каковы основные принципы кадровой политики Astana IT University по оплате труда и KPI?")
        await cdp.screenshot(E2E_DIR / "e2e_04_rbac_public_deny.png")
        (E2E_DIR / "e2e_04_rbac_public_deny.json").write_text(json.dumps(d4, ensure_ascii=False, indent=2), encoding="utf-8")
        ok4 = ("ОТКАЗ" in d4["meta"]) and not any("aitu_hr_policy_ru" in h for h in d4["hits_head"])
        results.append({"id": "S4_rbac_public_deny", "passed": ok4, "details": d4, "screenshot": "docs/e2e/e2e_04_rbac_public_deny.png"})

        # 5. RBAC hr -> HR ALLOW
        d5 = await run_rag_ui("hr", "hybrid", "Каковы основные принципы кадровой политики Astana IT University по оплате труда и KPI?")
        await cdp.screenshot(E2E_DIR / "e2e_05_rbac_hr_allow.png")
        (E2E_DIR / "e2e_05_rbac_hr_allow.json").write_text(json.dumps(d5, ensure_ascii=False, indent=2), encoding="utf-8")
        ok5 = ("ОТВЕТ" in d5["meta"]) and any("aitu_hr_policy_ru" in h for h in d5["hits_head"])
        results.append({"id": "S5_rbac_hr_allow", "passed": ok5, "details": d5, "screenshot": "docs/e2e/e2e_05_rbac_hr_allow.png"})

        # 6. Out-of-corpus refusal
        d6 = await run_rag_ui("public", "hybrid", "Какова минимальная ставка стипендии для докторантов в КазНУ имени аль-Фараби в 2025 году?")
        await cdp.screenshot(E2E_DIR / "e2e_06_ooc_refusal.png")
        (E2E_DIR / "e2e_06_ooc_refusal.json").write_text(json.dumps(d6, ensure_ascii=False, indent=2), encoding="utf-8")
        ok6 = ("ОТКАЗ" in d6["meta"])
        results.append({"id": "S6_ooc_refusal", "passed": ok6, "details": d6, "screenshot": "docs/e2e/e2e_06_ooc_refusal.png"})

        # 7. Defense Mode 5s TTS timeout badge (simulated stall in test tab)
        d7 = await run_rag_ui("public", "hybrid", "За сколько недель до защиты проводится предварительная защита магистерской диссертации в AITU?", voice_mode=True, stall_tts=True)
        await cdp.screenshot(E2E_DIR / "e2e_07_defense_tts_badge.png")
        (E2E_DIR / "e2e_07_defense_tts_badge.json").write_text(json.dumps(d7, ensure_ascii=False, indent=2), encoding="utf-8")
        ok7 = bool(d7["immediate_text_rendered"] and d7["tts_badge_visible"] and "озвучка недоступна" in d7["tts_badge"])
        results.append({"id": "S7_defense_tts_badge", "passed": ok7, "details": d7, "screenshot": "docs/e2e/e2e_07_defense_tts_badge.png"})

    return results


def main() -> None:
    procs = []
    httpd = start_static_server(AVARA_DIST, 4185)
    try:
        # Start rag_lab service if not up
        if not wait_http("http://127.0.0.1:8090/health", timeout_s=2.0):
            env = dict(os.environ)
            env["RAG_LAB_RERANKER_DEVICE"] = "cpu"
            p_rag = subprocess.Popen(
                [str(RAG_PY), "-m", "uvicorn", "rag_lab.service.app:app", "--host", "127.0.0.1", "--port", "8090"],
                cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            procs.append(p_rag)
            assert wait_http("http://127.0.0.1:8090/health", timeout_s=30.0), "rag_lab service failed to start"

        # Start AVARA thesis backend if not up
        if not wait_http("http://127.0.0.1:8080/api/settings", timeout_s=2.0):
            p_avara = subprocess.Popen(
                [str(AVARA_PY), "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8080"],
                cwd=str(AVARA_THESIS / "backend"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            procs.append(p_avara)
            assert wait_http("http://127.0.0.1:8080/api/settings", timeout_s=30.0), "AVARA backend failed to start"

        # Launch Chrome with temp profile + --load-extension + CDP
        cdp_port = 9229
        prof_dir = Path(tempfile.mkdtemp(prefix="avara_e2e_chrome_"))
        p_chrome = subprocess.Popen(
            [
                str(CHROME_EXE),
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={prof_dir}",
                f"--load-extension={AVARA_EXT}",
                "--no-first-run",
                "--no-default-browser-check",
                "--window-size=1280,900",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        procs.append(p_chrome)
        assert wait_http(f"http://127.0.0.1:{cdp_port}/json/list", timeout_s=15.0), "Chrome CDP did not start"

        results = asyncio.run(run_scenarios(cdp_port, 4185))
        n_pass = sum(1 for r in results if r["passed"])
        payload = {
            "extension_loaded_dir": str(AVARA_EXT),
            "n_total": len(results),
            "n_passed": n_pass,
            "all_passed": n_pass == len(results),
            "scenarios": results,
        }
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        for r in results:
            print(f"  [E2E] {r['id']:26s} passed={r['passed']}")
        print(f"E2E SUMMARY: {n_pass}/{len(results)} passed.")
        if n_pass != len(results):
            sys.exit(1)
    finally:
        httpd.shutdown()
        for p in reversed(procs):
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
