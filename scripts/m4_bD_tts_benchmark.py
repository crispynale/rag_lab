"""Block D (optional): Benchmark 20 Russian kiosk phrases on Edge-TTS (primary) vs Windows SAPI5 Irina (local offline fallback, OFF by default)."""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import tempfile
import time
import wave
from pathlib import Path

OUT_DIR = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab\results\m4_blockD")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PHRASES_20 = [
    "Предварительная защита магистерской диссертации проводится за четыре недели до основной защиты.",
    "В доступных для вашей роли документах нет ответа на этот вопрос.",
    "Для расчёта среднего балла GPA учитываются оценки по всем изученным дисциплинам.",
    "Служба внутреннего аудита подотчётна Совету директоров биржи.",
    "Академическая политика университета регламентирует порядок пересдачи экзаменов.",
    "Сотрудники обязаны соблюдать требования антикоррупционного комплаенса.",
    "Пожалуйста, уточните ваш запрос или обратитесь в деканат.",
    "Максимальный объём магистерской диссертации определяется методическими рекомендациями.",
    "Доступ к кадровым документам ограничен ролью специалиста по персоналу.",
    "При обнаружении конфликта интересов необходимо уведомить комплаенс-офицера.",
    "Обучающийся имеет право на апелляцию результатов итогового контроля.",
    "Проверка письменных работ на оригинальность является обязательной процедурой.",
    "Учебный год состоит из двух академических семестров и летнего семестра.",
    "Регламент внутренней безопасности запрещает передачу служебных данных третьим лицам.",
    "По всем вопросам стипендиального обеспечения обращайтесь в офис регистратора.",
    "План мероприятий по противодействию коррупции утверждается руководством организации.",
    "Для допуска к защите требуется положительный отзыв научного руководителя.",
    "Система контроля доступа фильтрует документы до этапа генерации ответа.",
    "Голосовой режим киоска формирует краткий ответ без технических ссылок.",
    "Спасибо за обращение! Если у вас есть другие вопросы, задайте их сейчас.",
]


async def bench_edge_tts(phrases: list[str], per_phrase_timeout_s: float = 12.0) -> dict:
    import edge_tts

    voice = "ru-RU-SvetlanaNeural"
    rows = []
    for idx, text in enumerate(phrases, 1):
        t0 = time.perf_counter()
        ttfa_ms = None
        total_bytes = 0
        ok = False
        err = None

        async def _one():
            nonlocal ttfa_ms, total_bytes
            comm = edge_tts.Communicate(text, voice)
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    data = chunk.get("data", b"")
                    if data:
                        if ttfa_ms is None:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        total_bytes += len(data)

        try:
            await asyncio.wait_for(_one(), timeout=per_phrase_timeout_s)
            ok = total_bytes > 0
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        total_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "idx": idx,
            "chars": len(text),
            "ok": ok,
            "ttfa_ms": round(ttfa_ms, 1) if ttfa_ms is not None else None,
            "total_ms": round(total_ms, 1),
            "audio_bytes": total_bytes,
            "error": err,
        })
        print(f"  [edge] {idx}/20 ok={ok} ttfa={rows[-1]['ttfa_ms']}ms total={rows[-1]['total_ms']}ms err={err}", flush=True)
    ok_rows = [r for r in rows if r["ok"]]
    ttfas = [r["ttfa_ms"] for r in ok_rows if r["ttfa_ms"] is not None]
    totals = [r["total_ms"] for r in ok_rows]
    exceeds_5s = sum(1 for r in rows if (not r["ok"]) or (r["ttfa_ms"] is not None and r["ttfa_ms"] > 5000.0))
    return {
        "engine": "edge-tts (primary, default)",
        "voice": voice,
        "offline": False,
        "vram_mb": 0,
        "n_total": len(phrases),
        "n_ok": len(ok_rows),
        "exceeds_5s_defense_timeout": exceeds_5s,
        "ttfa_p50_ms": round(statistics.median(ttfas), 1) if ttfas else None,
        "ttfa_p95_ms": round(sorted(ttfas)[int(0.95 * (len(ttfas) - 1))], 1) if ttfas else None,
        "ttfa_max_ms": round(max(ttfas), 1) if ttfas else None,
        "total_p50_ms": round(statistics.median(totals), 1) if totals else None,
        "total_p95_ms": round(sorted(totals)[int(0.95 * (len(totals) - 1))], 1) if totals else None,
        "rows": rows,
    }


def bench_sapi5_irina(phrases: list[str]) -> dict:
    """Benchmark Windows SAPI5 Microsoft Irina Desktop via a single PowerShell session writing WAV files."""
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        phrases_file = td_path / "phrases.json"
        phrases_file.write_text(json.dumps(phrases, ensure_ascii=False), encoding="utf-8")
        ps_script = td_path / "bench_sapi.ps1"
        ps_script.write_text(
            f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice('Microsoft Irina Desktop')
$phrases = Get-Content -Raw -Encoding UTF8 '{phrases_file}' | ConvertFrom-Json
$results = @()
$i = 0
foreach ($p in $phrases) {{
    $i++
    $outWav = Join-Path '{td_path}' ("p_" + $i + ".wav")
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $ok = $true
    $err = $null
    try {{
        $synth.SetOutputToWaveFile($outWav)
        $synth.Speak($p)
        $synth.SetOutputToNull()
    }} catch {{
        $ok = $false
        $err = $_.Exception.Message
    }}
    $sw.Stop()
    $results += [PSCustomObject]@{{
        idx = $i
        chars = $p.Length
        ok = $ok
        total_ms = [math]::Round($sw.Elapsed.TotalMilliseconds, 1)
        wav_path = $outWav
        error = $err
    }}
}}
$synth.Dispose()
$results | ConvertTo-Json -Compress
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        raw = json.loads(proc.stdout.strip())
        if isinstance(raw, dict):
            raw = [raw]
        rows = []
        for item in raw:
            wav_p = Path(item["wav_path"])
            dur_s = None
            size_b = 0
            if wav_p.exists():
                size_b = wav_p.stat().st_size
                try:
                    with wave.open(str(wav_p), "rb") as wf:
                        dur_s = round(wf.getnframes() / float(wf.getframerate()), 2)
                except Exception:
                    dur_s = None
            rows.append({
                "idx": item["idx"],
                "chars": item["chars"],
                "ok": bool(item["ok"]) and size_b > 44,
                "ttfa_ms": item["total_ms"],
                "total_ms": item["total_ms"],
                "audio_bytes": size_b,
                "audio_duration_s": dur_s,
                "error": item.get("error"),
            })
        ok_rows = [r for r in rows if r["ok"]]
        totals = [r["total_ms"] for r in ok_rows]
        durs = [r["audio_duration_s"] for r in ok_rows if r["audio_duration_s"] is not None]
        return {
            "engine": "windows-sapi5 (local offline fallback, OFF by default)",
            "voice": "Microsoft Irina Desktop (ru-RU)",
            "offline": True,
            "vram_mb": 0,
            "n_total": len(phrases),
            "n_ok": len(ok_rows),
            "ttfa_p50_ms": round(statistics.median(totals), 1) if totals else None,
            "ttfa_p95_ms": round(sorted(totals)[int(0.95 * (len(totals) - 1))], 1) if totals else None,
            "ttfa_max_ms": round(max(totals), 1) if totals else None,
            "total_p50_ms": round(statistics.median(totals), 1) if totals else None,
            "total_p95_ms": round(sorted(totals)[int(0.95 * (len(totals) - 1))], 1) if totals else None,
            "mean_audio_duration_s": round(statistics.mean(durs), 2) if durs else None,
            "rows": rows,
        }


def main() -> None:
    edge_res = asyncio.run(bench_edge_tts(PHRASES_20))
    sapi_res = bench_sapi5_irina(PHRASES_20)
    payload = {
        "n_phrases": len(PHRASES_20),
        "edge_tts": edge_res,
        "windows_sapi5": sapi_res,
    }
    out_file = OUT_DIR / "tts_benchmark_20.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Edge-TTS: {edge_res['n_ok']}/{edge_res['n_total']} ok, TTFA p50={edge_res['ttfa_p50_ms']}ms, p95={edge_res['ttfa_p95_ms']}ms, max={edge_res['ttfa_max_ms']}ms")
    print(f"SAPI5 Irina: {sapi_res['n_ok']}/{sapi_res['n_total']} ok, latency p50={sapi_res['ttfa_p50_ms']}ms, p95={sapi_res['ttfa_p95_ms']}ms, max={sapi_res['ttfa_max_ms']}ms, mean_dur={sapi_res['mean_audio_duration_s']}s")


if __name__ == "__main__":
    main()
