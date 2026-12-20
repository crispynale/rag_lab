# Итоговый отчёт по Миссии 6 (`final_report_m6.md`, теги `m6-done`, `thesis-v1.3`)

**Дата:** 2026-12-20 | **Расход API Миссии 6:** **`$0.0000`** (`0` платных вызовов при лимите `$1.00`; накопительно `$1.0636` / `6 669` вызовов) | **Скан утечки ключей:** **`0` реальных утечек**.

---

## 1. Единые определения задержек и автоматическая сверка (`docs/metrics_definitions.md`)
- Созданы единый источник истины `results/m6/canonical_latencies.json` и документ `docs/metrics_definitions.md` со строгими определениями пяти метрик: `retrieval_ms` (задержка поиска с реранкером), `llm_ttft_ms` (TTFT генератора без поиска), `e2e_ttft_ms` (`retrieval_ms + llm_ttft_ms`, сквозной TTFT), `e2e_total_ms` (сквозная задержка полного текстового ответа) и `tts_ttfa_ms` (задержка до первого байта аудио).
- Все ключевые документы приведены к единым определениям и числам: `docs/results_final.md`, `docs/kiosk_runbook.md`, `docs/defense_qa.md`, `docs/supervisor_brief.md`, `docs/DEFENSE_START_HERE.md`, `docs/chapter_drafts/03_results.md`.
- В `scripts/verify_claims.py` добавлена **21 новая проверка согласованности задержек и формулировок** между документами и JSON-результатами (`47/47 passed`).

## 2. Прогрев GPU-реранкера и выбор режима по умолчанию (`results/m6/gpu_warmup_3x30q.json`)
- В `rag_lab/service/app.py` (`RAGServiceState._load`) добавлены загрузка и пробный прогрев реранкера на старте сервиса (`reranker_warmed_up=True`, `reranker_warmup_ms`, поддержка `RAG_LAB_RERANKER_DEVICE`).
- Проведены **два независимых прогона по 30 вопросов при выключенном 3D-аватаре** + **один прогон при включённом 3D-аватаре** с прогретым GPU-реранкером `bge-reranker-v2-m3` + `Ollama gemma4:e2b (think=False)`:
  - `avatar_off_run1`: **`30/30` (`100.0% [88.4%, 100.0%]`, `0` ошибок)**, пик VRAM **`6.69 GB` (`6 854 MB ≤ 7.0 GB`)**, `retrieval_ms = 28.8 ms`, `llm_ttft_ms = 246.4 ms`, **`e2e_ttft_ms = 278.2 ms`**, **`e2e_total_ms = 1 757.2 ms`**.
  - `avatar_off_run2`: **`30/30` (`100.0% [88.4%, 100.0%]`, `0` ошибок)**, пик VRAM **`6.66 GB` (`6 822 MB ≤ 7.0 GB`)**, `retrieval_ms = 30.6 ms`, `llm_ttft_ms = 257.6 ms`, **`e2e_ttft_ms = 288.6 ms`**, **`e2e_total_ms = 1 781.8 ms`**.
  - `avatar_on_run1`: `30/30`, пик `6.68 GB` (`6 839 MB`), `e2e_ttft_ms = 286.5 ms`.
- **Решение по правилу:** так как оба прогона без аватара прошли `30/30` при пике `≤ 7.0 GB`, **GPU-реранкер (`RAG_LAB_RERANKER_DEVICE=cuda`) закреплён режимом по умолчанию для `local` при выключенном аватаре** в `scripts/start_kiosk_demo.ps1`, а при включённом аватаре (`-AvatarOn`) оставлен **CPU-реранкер (`5.16 GB` VRAM, `e2e_ttft_ms = 3 421.8 ms`)**.

## 3. Пометка `in_corpus_hard` / `unanswerable` как предварительных и оговорка теста на ошибки
- Во всех документах (`results_final.md`, `DEFENSE_START_HERE.md`, `defense_qa.md`, `supervisor_brief.md`, `chapter_drafts/03_results.md`, `limitations_statement_ru.md`, `threats_to_validity.md`) все статистики по `in_corpus_hard` (`n=16`) и `unanswerable` / `out_of_corpus` (`n=18`) помечены как **«предварительные (чувствительность автоматической валидации для этого типа 70.8%)»** с явным указанием `n` рядом с каждой долей.
- В описание теста с внесёнными ошибками (`limitations_statement_ru.md`, `threats_to_validity.md`, `results_final.md`) добавлена явная оговорка, что **грубые синтетические искажения не отражают тонкие смысловые и юридические ошибки**.

## 4. Итоговая проверка и заморозка `thesis-v1.3`
- `scripts/run_all.py --quick`: **`.venv` `32/32`**, **`.venv-retrieval` `31/31`**, **`verify_claims.py` `47/47 passed`**.
- `Avara_Widget/main` (`6ea5c5d`) и `Codex\legacy_folder` не изменялись; push не выполнялся; код озвучки не изменялся.
- Все проверки зелёные → установлены теги **`m6-done`** и **`thesis-v1.3`**.
