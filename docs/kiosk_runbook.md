# Runbook чат-виджета: запуск, проверка и переключение режимов (`AVARA + rag_lab`)

**Платформа:** Windows 11, NVIDIA RTX 3070 8 GB VRAM, Ollama (`gemma4:e2b`), `rag_lab` (`127.0.0.1:8090`), `Avara_Widget-thesis-rag` (`127.0.0.1:8080`, ветка `thesis/rag-integration`).

---

## 1. Запуск и остановка одной командой

### Запуск «виджет-демо» (локальный режим по умолчанию)
```powershell
cd "D:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab"
.\scripts\start_kiosk_demo.ps1 -Mode local
```
Скрипт автоматически:
1. Проверяет `Ollama` (`http://127.0.0.1:11434/api/tags`) и при необходимости запускает `ollama serve`.
2. Запускает сервис `rag_lab` на `http://127.0.0.1:8090` (через `.venv\Scripts\python.exe -m uvicorn`).
3. Запускает backend AVARA из worktree `Avara_Widget-thesis-rag\backend` на `http://127.0.0.1:8080` (через `..\Avara_Widget\backend\.venv\Scripts\python.exe -m uvicorn`).
4. Проверяет `/health` и сохраняет PID процессов в `results/kiosk_demo_pids.json`.

### Остановка одной командой
```powershell
.\scripts\stop_kiosk_demo.ps1
```

---

## 2. Быстрая проверка работоспособности
```powershell
Invoke-RestMethod http://127.0.0.1:8090/health
Invoke-RestMethod http://127.0.0.1:8080/api/settings
```
- Демо-интерфейс `rag_lab`: открыть `http://127.0.0.1:8090/` в Chrome.
- Chrome-расширение AVARA: в `chrome://extensions/` загрузить распакованное расширение из `D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag\dist-extension`, открыть настройки виджета → **«Провайдер RAG → Корпоративный RAG (rag_lab Thesis)»**.

---

## 3. Переключение режимов (`local` / `hybrid` / `cloud`)

| Режим | Запуск / параметр запроса | Генератор | Когда использовать |
|---|---|---|---|
| **`local`** *(по умолчанию)* | `.\scripts\start_kiosk_demo.ps1 -Mode local` (или `"mode": "local"`, `"ollama_model": "gemma4:e2b"`) | Ollama `gemma4:e2b` (`think=False`) | Закрытый контур без выхода данных в облако (ДСП/ПДн), 8 GB VRAM. |
| **`hybrid`** *(лучшее качество)* | `.\scripts\start_kiosk_demo.ps1 -Mode hybrid` (или `"mode": "hybrid"`) | Локальный поиск `rag_lab` + OpenAI `gpt-6-luna` | Максимальная точность (`0.872`) для публичных политик (ключ берётся только из `rag_lab/secrets.py`). |
| **`cloud`** | `.\scripts\start_kiosk_demo.ps1 -Mode cloud` (или `"mode": "cloud"`) | Облачный контур | Сравнительный демо-режим. |

Переключение роли RBAC (`public` / `staff` / `hr` / `management`) и голосового режима (`voice_mode: true`) доступно в UI виджета AVARA и на странице `http://127.0.0.1:8090/`.

---

## 4. Замеры «чат-виджет целиком» (30 последовательных вопросов, `results/m3_block5/kiosk_benchmark_30q.json`)

| Показатель | Измеренное значение | Комментарий |
|---|---:|---|
| Успешность (30 последовательных вопросов SSE) | **30 / 30 (`0` ошибок)** | Стабильная работа без сбоев. |
| TTFT / Total (p50, прогретая `gemma4:e2b`) | **1 516 ms / 1 522 ms** (`p95: 2 237 ms`) | Холодный 1-й запрос (загрузка модели): `10 550 ms`. |
| Пик VRAM (`rag_lab` + AVARA + Ollama `gemma4:e2b` + Chrome) | **4 693 / 8 192 MB** (свободно **3 326 MB**) | При добавлении `bge-reranker-v2-m3` на GPU (`+1 498 MB`) + 3D-аватара (`~400 MB`) прогноз пика `~6 591 MB` (запас `~1.6 GB > 0.7 GB`). |
| Дрейф VRAM за 30 вопросов | **−14.2 MB** | Утечек видеопамяти нет. |
| RAM процессов после 30 вопросов | Ollama `6.32 GB`, Chrome `3.67 GB`, Python `0.52 GB` | Укладывается в 16+ GB RAM. |
| Edge-TTS TTFA (`ru-RU-SvetlanaNeural`, `n=5`) | **15.09 s** медиана (`4/5` успешно, `1/5` обрыв WS 1006) | Сквозное «вопрос → первый звук» `~16.6 s` определяется облачным Edge-TTS (`91%` времени), а не RAG (`1.5 s`). |
| Запасной вариант (реранкер `bge-reranker-v2-m3` на CPU) | `top_5`: **1 183 ms**, `top_8`: **1 813 ms** (`0 MB VRAM`) | **Режим по умолчанию для `local` (Миссия 4, Блок C)!** |

---

## 4.1. Реальный замер полного стека с Chrome 3D-аватаром и GPU-реранкером (Миссия 4, Блок C)

Артефакты: `results/m4_blockC/{real_kiosk_vram_30q.json, fallback_cpu_rerank_30q.json}`.

| Конфигурация (RTX 3070 8 GB, Windows 11, Chrome 3D-аватар открыт ≥ 2 мин) | База ОС | +Chrome 3D-аватар | +GPU реранкер | **Пик VRAM (с `gemma4:e2b`)** | Успешность (30 Q) | `p50 TTFT` |
|---|---:|---:|---:|---:|---:|---:|
| **GPU `bge-reranker-v2-m3` + `gemma4:e2b`** *(прогноз М3: `6.59 GB`)* | 2 379 MB | 3 223 MB (`+844 MB`) | 4 755 MB (`+1 532 MB`) | **Отказ (`HTTP 503`)** — нехватка VRAM | **0 / 30** | — |
| **CPU `bge-reranker-v2-m3` (`0 MB`) + `gemma4:e2b`** *(новый дефолт `local`)* | 2 394 MB | 3 176 MB (`+782 MB`) | 0 MB | **5 280 MB (`5.16 GB`, свободно `2.67 GB`)** | **30 / 30 (`0` ошибок)** | **`2 239 ms`** (`~3.42 s` с CPU-реранком) |

**Корректировка вывода Миссии 3:** аналитический прогноз Миссии 3 (`6.59 GB`) не учитывал реальную видеопамять Windows WDDM (`2.38 GB`) и WebGL 3D-аватара Chrome (`+844 MB`, вдвое выше оценки `400 MB`). На 8 ГБ видеокарте одновременное удержание GPU-реранкера и `gemma4:e2b` приводит к `HTTP 503` в Ollama. Перенос реранкера на CPU (`RAG_LAB_RERANKER_DEVICE=cpu`, `top_5 = 1 183 ms`) обеспечивает **`30/30` стабильной работы**, пик **`5.16 GB ≤ 7.2 GB`**, запас `2.67 GB` и дрейф `-19.8 MB` — эта конфигурация закреплена по умолчанию для режима `local` в `scripts/start_kiosk_demo.ps1`.

### 4.2. Профиль чат-виджета по умолчанию в `thesis-v1.3`: «3D-аватар выключен, голос включён» + прогретый GPU-реранкер (Миссии 5–6)
Единые определения всех задержек приведены в `docs/metrics_definitions.md` (`results/m6/canonical_latencies.json`).
- В `src/App.jsx` (`DEFAULT_SETTINGS`) установлено **`showAvatar: false`** при сохранённом **`audioEnabled: true`** (экономия VRAM Chrome: `651 MB`).
- В `rag_lab/service/app.py` добавлен **прогрев реранкера на старте сервиса** (`reranker_warmed_up=True`).
- **Результаты двух независимых прогонов по 30 вопросов с прогретым GPU-реранкером без аватара (`results/m6/gpu_warmup_3x30q.json`):**

| Профиль (`gemma4:e2b think=False`, RTX 3070 8 GB) | Успех (`n=30`) [95% ДИ К–П] | Пик VRAM | `retrieval_ms` (p50) | `llm_ttft_ms` (p50) | **`e2e_ttft_ms` (p50)** | **`e2e_total_ms` (p50)** | Статус |
|---|---:|---:|---:|---:|---:|---:|---|
| **Аватар ВЫКЛ., прогретый GPU-реранкер (Run 1)** | **`30/30` (`100.0% [88.4%, 100.0%]`)** | **`6.69 GB` (`6 854 MB`)** | `28.8 ms` | `246.4 ms` | **`278.2 ms`** | **`1 757.2 ms`** | **Дефолт `local` (аватар ВЫКЛ.)** |
| **Аватар ВЫКЛ., прогретый GPU-реранкер (Run 2)** | **`30/30` (`100.0% [88.4%, 100.0%]`)** | **`6.66 GB` (`6 822 MB`)** | `30.6 ms` | `257.6 ms` | **`288.6 ms`** | **`1 781.8 ms`** | **Подтверждено (оба ≤ 7.0 GB)** |
| Аватар ВЫКЛ., CPU-реранкер (`m5_blockB`) | `30/30` (`100.0% [88.4%, 100.0%]`) | `~4.5 GB` | `1 198.4 ms` | `252.9 ms` | `1 451.3 ms` | `3 140.1 ms` | Запасной режим |
| **Аватар ВКЛ., CPU-реранкер (`m4_blockC`)** | **`30/30` (`100.0% [88.4%, 100.0%]`)** | **`5.16 GB` (`5 280 MB`)** | `1 183.0 ms` | `2 238.8 ms` | **`3 421.8 ms`** | — | **Дефолт `local -AvatarOn`** |

**Итоговое правило запуска (`scripts/start_kiosk_demo.ps1`):**
- `.\scripts\start_kiosk_demo.ps1 -Mode local` (аватар ВЫКЛ. по умолчанию) → **`RAG_LAB_RERANKER_DEVICE=cuda`** (прогретый GPU-реранкер, `e2e_ttft = 278.2 ms`).
- `.\scripts\start_kiosk_demo.ps1 -Mode local -AvatarOn` (если 3D-аватар включён вручную) → **`RAG_LAB_RERANKER_DEVICE=cpu`** (`5.16 GB` VRAM, без риска OOM под WebGL).
- «Режим защиты» (`5.0 с` тайм-аут `tts_ttfa_ms` для Edge-TTS `7 168.2 ms`) остаётся включённым; запуск Chrome с расширением — `.\scripts\launch_kiosk_chrome.ps1`.

---

## 5. Типовые проблемы и решения

1. **`uvicorn.exe` в `Avara_Widget\backend\.venv`:** запускатели пересозданы в Миссии 4 (Блок B) — теперь работают и `uvicorn.exe`, и `python.exe -m uvicorn`.
2. **Ollama не отвечает (`ConnectionRefusedError` на 11434):** запустите `ollama serve` или перезапустите `start_kiosk_demo.ps1`.
3. **Задержка или обрыв звука Edge-TTS (WS close 1006):** внешнее ограничение облачного Microsoft Edge-TTS; для промышленного чат-виджета рекомендуется переключение на локальный CPU-TTS (Piper / Silero ONNX, `~200 ms`, `0 MB VRAM`).
4. **Нехватка VRAM на видеокартах ≤ 6 GB:** переведите реранкер `bge-reranker-v2-m3` на CPU с `top_n=5` (`1.18 s`, `0 MB VRAM`) и/или снизьте `num_ctx` в Ollama до `2048`.
