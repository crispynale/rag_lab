# Краткий чек-лист действий человека перед защитой (`HUMAN_TODO.md`)

Всего **7 шагов** (~70 минут суммарно); всё остальное автоматизировано и зафиксировано в теге `thesis-v1.1`.

1. **Этап 1 (обязательный минимум, ~30 мин) — разметить 30 спорных + 40 случайных вопросов в `/final`:**
   ```powershell
   .\.venv\Scripts\python.exe -m eval.review.serve
   # Открыть http://127.0.0.1:8765/final (режим «Минимум» включён по умолчанию; можно прервать и продолжить)
   ```
2. **Этап 2 (опционально, ~15 мин) — аудит LLM-судьи (`judge_audit`, 40 ответов):** в том же `/final` переключить режим на «Полный» и разметить вкладку «Этап 2: Судья».
3. **Пересчитать таблицы «серебро → золото» (~2 мин):** нажать «Завершить и пересчитать» в `/final` или выполнить:
   ```powershell
   .\.venv\Scripts\python.exe scripts\compute_validation_precision.py
   .\.venv\Scripts\python.exe scripts\compute_judge_agreement.py
   .\.venv\Scripts\python.exe scripts\rerun_on_reviewed.py
   ```
4. **Переподключить Chrome-расширение после переименования `Avara_Widget` (~2 мин):** в `chrome://extensions/` загрузить распакованное расширение из `D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag\dist-extension`.
5. **Запустить и визуально проверить киоск-демо (~5 мин):**
   ```powershell
   .\scripts\start_kiosk_demo.ps1 -Mode local
   # Проверить http://127.0.0.1:8090/ (включён «Режим защиты» 5 с TTS), виджет AVARA и офлайн-резерв docs/demo_fallback.html, затем:
   .\scripts\stop_kiosk_demo.ps1
   ```
6. **Принять решение по Git `Avara_Widget` и Codex (~5 мин):** (а) обновить путь проекта в Codex/IDE на `Antigravity\Avara_Widget`, (б) решить, оставить или откатить 1-строчный коммит `c5bb3e3` (`ANTIGRAVITY_HANDOFF.md`) в `Avara_Widget/main` и когда мержить `thesis/rag-integration` (`docs/change_audit.md`, `docs/avara_merge_guide.md`). *(Запускатели `Avara_Widget\backend\.venv\Scripts` уже пересозданы и проверены в Миссии 4.)*
7. **Отправить научному руководителю `docs/supervisor_brief.md` и пакет `docs/review_package_for_claude.md` (~5 мин):** согласовать правки текста на основе черновиков в `docs/chapter_drafts/`.
