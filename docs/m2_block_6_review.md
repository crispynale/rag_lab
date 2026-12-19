# Самопроверка Миссии 2 — Блок 6 (Рабочий сервис на полном конвейере)

**Дата:** 2026-12-19 | **Тег:** `m2-6-done`

1. **Утверждения и доказательства:** `rag_lab/service/app.py` поддерживает полный конвейер (`RAG_LAB_RETRIEVER=full` → `docling_t1 + e5-small + BM25 + RRF + bge-reranker-v2-m3`) и лёгкий режим (`bm25`), условный транслит, RBAC `pre_filter`, санитайзер + Output Guard, режимы `cloud|hybrid|local`, голосовой режим `voice_mode`, SSE-стриминг `/ask/stream`, тайминги по этапам, rate limiter и CORS; `demo.html` содержит переключатель «без защиты»; `scripts/start_service.ps1` и `docs/service_api.md` готовы.
2. **Тесты:** `pytest tests/test_service.py` — `5 passed` (health, config без секретов, RBAC pre_filter vs bypass_protection, восстановление транслита, 5 параллельных запросов).
3. **Утечка секретов:** `/config` и логи не содержат ключей; скан памяти `0`.
4. **Риски:** в prod необходимо отключать демо-флаг `bypass_protection` и ставить внешний rate limiter за reverse proxy.
5. **Расход API:** `$0.0000` в Блоке 6.
