# Самопроверка Фазы G (Скрипт пересчёта на human-reviewed наборе и итоговый отчёт)

**Дата:** 2026-12-19  
**Расход API в Фазе G:** `$0.0000` (итого по миссии: `$0.4803 / $5.00`, 9.61% лимита).

---

## Чек-лист из 5 пунктов

1. **Проверен ли `scripts/rerun_on_reviewed.py`?**
   - **Да.** При отсутствии `eval/goldset_reviewed.jsonl` скрипт печатает пошаговую инструкцию ручного ревью и завершается с кодом `0`. При наличии файла (≥ 120 принятых/исправленных записей) формирует `eval/goldset_final.jsonl` с приоритетом решений человека и пересчитывает фазы B, C, D.

2. **Пройдены ли все автотесты репозитория?**
   - **Да.** `17 passed` в `.venv` (`test_ingest.py`, `test_security.py`, `test_service.py`) и `19 passed` в `.venv-retrieval` (все retrieval/eval/ooc тесты) — итого **36/36 зелёных**.

3. **Подтверждена ли неприкосновенность `Avara_Widget` и отсутствие утечки ключа?**
   - **Да.** `git -C Avara_Widget status --short --branch` → `## main...origin/main` (0 изменений). Финальный скан памяти по всему `rag_lab` → `0` вхождений ключа OpenAI.

4. **Проставлены ли все git-теги фаз?**
   - **Да:** `phase-A-done`, `phase-B-done`, `phase-C-done`, `phase-D-done`, `phase-E-done`, `phase-F-done`, `phase-G-done`.

5. **Ключевые артефакты Фазы G:**
   - `scripts/rerun_on_reviewed.py`
   - `docs/final_report.md` (продублирован в артефакт и чат)
   - `docs/progress_log.md`, `docs/decisions.md`
