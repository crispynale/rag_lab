# Документация API сервиса `rag_lab` (`rag_lab/service/app.py`)

## Запуск (localhost по умолчанию)
```powershell
# Быстрый запуск (BM25 + RBAC pre_filter, .venv, 0 MB VRAM)
.\scripts\start_service.ps1

# Полный конвейер (docling_t1 + e5-small + BM25 + RRF + bge-reranker-v2-m3, .venv-retrieval)
.\scripts\start_service.ps1 -Retriever full
```
Веб-демо открывается на `http://127.0.0.1:8090`.

## Безопасность сервиса
- **Привязка:** по умолчанию строго `127.0.0.1:8090` (не слушает `0.0.0.0`).
- **CORS:** белый список локальных источников (`RAG_LAB_CORS_ORIGINS`), `allow_credentials=False`.
- **Rate limit:** скользящее окно (`RAG_LAB_RATE_LIMIT_RPM=120` req/min на IP → HTTP 429).
- **Секреты:** API-ключи никогда не возвращаются эндпоинтами `/config`, `/health`, `/ask`, `/search` и не пишутся в `results/service_traces.jsonl`.

## Эндпоинты
| Метод и путь | Описание |
|---|---|
| `GET /` | Одностраничное демо (вопрос, ответ, источники, роль, режим, тайминги, переключатель «без защиты») |
| `GET /health` | Healthcheck: статус прогрева, `ingest_run`, `retriever_backend`, число документов/чанков, `vram_used_mb` |
| `GET /config` | Публичная конфигурация без секретов (роли, режимы, дефолтные модели, лимиты) |
| `POST /search` | Поиск с RBAC `pre_filter`, условным восстановлением транслита и санитизацией (`timing_ms`) |
| `POST /ask` | Полный RAG (`mode: hybrid|local|cloud`, `voice_mode: bool`, `bypass_protection: bool`, `spoken_text`, `sources[]`, `output_guard_triggered`, `timing_ms`) |
| `POST /ask/stream` | Потоковая SSE-выдача (`event: sources`, `event: token`, `event: done`) для виджета AVARA |
