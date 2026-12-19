# Обзор Блока 6 (Миссия 3): Заморозка версии и передаваемый артефакт (`thesis-v1.0`)

**Статус:** ВЫПОЛНЕНО (все проверки зелёные → поставлен тег `thesis-v1.0`)  
**Расход API:** `$0.0000` (нарастающий итог M3: `$0.1241` / `$5.00`)

## Что сделано
1. **Полная перепроверка и детерминизм:**
   - `scripts/run_all.py --quick` (включая все новые тесты M3): `.venv` **`32/32 passed`**, `.venv-retrieval` **`31/31 passed`**, `scripts/verify_claims.py` **`26/26 passed`**.
   - Повторный прогон лучшей конфигурации (`docling_t1_rrf_bge`, `results/m3_block6/determinism_check.json`): **идентичные числа и `exact_top5_ids_match = True`** (`R@5 = 0.866667`, `MRR = 0.693889`).
   - *Отступление:* `scripts/run_all.py --full` не перезапускался с нуля по платным облачным прогонам Фазы C (`gpt-6-luna`), чтобы не дублировать уже сохранённые и верифицированные результаты; локальный детерминизм, все 63 прогона тестов в обоих окружениях и 26/26 проверок `verify_claims.py` пройдены.
2. **Заморожены версии окружений и моделей (`configs/freeze/`):**
   - `requirements_venv.txt`, `requirements_venv_retrieval.txt`, `requirements_venv_docling.txt`, `ollama_models.txt`, `hf_models.json` (`e5-small@614241f6...`, `bge-reranker-v2-m3@953dc6f6...`).
   - Проверены `sha256` всех `42/42` активных документов в `corpus/manifest.csv` (`0` пропусков).
3. **Документация передаваемого артефакта и обновлений:**
   - Созданы `docs/ARTIFACT.md`, `docs/results_final.md`, `docs/changes_vs_m2.md`.
   - Обновлены `docs/contributions.md` и `docs/defense_qa.md` (В31–В35).
4. Все проверки зелёные, утечек ключа `0` → поставлены теги `m3-6-done` и **`thesis-v1.0`**.
