# Список ручных действий для человека (`HUMAN_TODO.md`)

Всё, что можно было выполнить автоматически, уже сделано и воспроизводится одной командой (`scripts/run_all.py`). Ниже — единый минимальный список действий, требующих человеческой экспертизы перед защитой диссертации.

---

## 1. Единая финальная сессия верификации (~45–60 минут)
Запустите сервер ревью и откройте единую 3-вкладочную страницу `/final`:
```powershell
.\.venv\Scripts\python.exe -m eval.review.serve
# Открыть в браузере: http://127.0.0.1:8765/final
```
Внутри одной сессии с горячими клавишами (`A`/`M`/`R`/`N`/`P`) и автосохранением:
1. **Вкладка 1 (`human_queue`, 30 спорных вопросов, ~15 мин):** принять или отклонить спорные вопросы Фазы A.
2. **Вкладка 2 (`audit_sample`, 60 случайных автопринятых, ~25 мин):** проверить точность автоматической двойной валидации.
3. **Вкладка 3 (`judge_audit`, 40 случайных ответов, ~15 мин):** откалибровать LLM-судью (`gpt-6-luna` / `qwen2.5:7b`) против вашей оценки.
4. Нажать **«Завершить и пересчитать»** (или запустить вручную):
   ```powershell
   .\.venv\Scripts\python.exe scripts\compute_validation_precision.py
   .\.venv\Scripts\python.exe scripts\compute_judge_agreement.py
   .\.venv\Scripts\python.exe scripts\rerun_on_reviewed.py
   ```
   После этого обновится `docs/results_summary_reviewed.md` («серебро → золото»), и в тексте диссертации можно заменить `validation_level="auto_dual (серебряный)"` на `human_reviewed`.

## 2. Опционально: проверка пакета для ревью Claude (~5 минут)
- Передайте файл `docs/review_package_for_claude.md` другому ИИ-ассистенту (Claude) и сохраните его замечания в `docs/claude_feedback/`.

## 3. Проверка и слияние ветки AVARA (`thesis/rag-integration`, ~10 минут)
1. Запустить сервис `rag_lab`: `.\scripts\start_service.ps1`
2. Запустить AVARA из worktree `D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag` (используя `..\Avara_Widget\backend\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8080`), выбрать «Провайдер RAG → Корпоративный RAG (rag_lab Thesis)» и проверить 2–3 сценария из `docs/demo_scenarios.md`.
3. При готовности смержить по инструкции в `docs/avara_merge_guide.md`.

## 4. Действия после переименования папки в `Avara_Widget` (см. `docs/change_audit.md`, ~5 минут)
1. **Переподключить Chrome-расширение:** в `chrome://extensions/` удалить старую ссылку и загрузить распакованное расширение из `D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag\dist-extension` (или `Avara_Widget\dist-extension` после слияния).
2. **Обновить путь проекта в Codex / IDE:** если проект открывался из старой папки, переоткрыть `D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget`.
3. **Опционально — пересоздать `Avara_Widget\backend\.venv`:** после переименования `.exe`-обёртки (`uvicorn.exe`, `pip.exe`) содержат старый путь; пока достаточно запускать `python.exe -m uvicorn` и `python.exe -m pip`, либо пересоздать venv.
4. **Решить судьбу коммита `c5bb3e3` на `Avara_Widget/main`:** ветка `main` сейчас `ahead 1` относительно `origin/main` (1 строка в `ANTIGRAVITY_HANDOFF.md`) — решить, пушить ли его в `origin` или откатить.

## 5. Организационные шаги для внедрения в AITU (после защиты)
- Согласовать матрицу ролей `configs/security/roles.yaml` с ИТ-службой AITU и перевести `user_role` с клиентского селектора на серверный JWT/SSO.
