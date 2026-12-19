# Самопроверка Фазы E (FastAPI-сервис, демо-UI, план интеграции с AVARA, сценарии защиты)

**Дата:** 2026-12-19  
**Расход API в Фазе E:** `< $0.001` (живой smoke-тест `/ask` на 2 запросах).

---

## Чек-лист из 5 пунктов

1. **Что может быть неправильно в этой фазе?**
   - В `rag_lab/service/app.py` (запускаемом из основного `.venv`) встроен самодостаточный `LightweightBM25` с RBAC `pre_filter` и санитайзером, чтобы сервис стартовал мгновенно без загрузки PyTorch/FAISS/CUDA в `.venv`. В production-развёртывании (как описано в `docs/avara_integration_plan.md`) рекомендуется подключать полный `RetrievalEngine` (`hybrid_rrf` / `bge-reranker-v2-m3`) из `.venv-retrieval`.
   - Демо-UI позволяет выбирать `user_role` в выпадающем списке для наглядной демонстрации RBAC на защите; в реальной интеграции с AVARA (`docs/avara_integration_plan.md`, разд. 4.1) роль должна извлекаться исключительно из серверного JWT/SSO-токена.

2. **Проверены ли эндпоинты FastAPI и RBAC на реальных тестах?**
   - **Да.** `pytest tests/test_service.py` — `4 passed` (`/health`, `/config`, `/` HTML, RBAC `public` vs `hr` для `aitu_hr_policy_ru`, RBAC `staff` vs `management` для `kase_internal_audit_reg_ru`), плюс живой smoke-тест `POST /ask` (ответ с цитатой `[C1]` на RU-вопросе и отказ/фильтрация HR-документа для `public`).

3. **Остался ли репозиторий `Avara_Widget` (AVARA) строго нетронутым?**
   - **Да.** План интеграции `docs/avara_integration_plan.md` написан на основе ранее проведённого read-only аудита; в `Avara_Widget` не изменено и не создано ни одного файла.

4. **Подготовлены ли все 8 сценариев защиты?**
   - **Да.** Описаны в `docs/demo_scenarios.md` и встроены кнопками быстрого заполнения в `rag_lab/service/demo.html`.

5. **Ключевые артефакты Фазы E:**
   - `rag_lab/service/{__init__.py, app.py, demo.html}`
   - `tests/test_service.py` (4/4 зелёных)
   - `docs/avara_integration_plan.md`
   - `docs/demo_scenarios.md`
