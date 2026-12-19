# Передаваемый артефакт исследования (`rag_lab`, версия `thesis-v1.0`)

## 1. Структура репозитория
- `rag_lab/` — ядро исследования:
  - `ingest/` — парсеры (`PyMuPDF`, `pymupdf4llm`, `Docling`), чанкинг (`fixed`, `recursive`, `parent-child`), очистка;
  - `retrieval/` — BM25 (`stem`), Dense (`e5-small`), Hybrid RRF, Rerank (`bge-reranker-v2-m3`), `query_enhancer.py`, `versioning.py` (`only_current=True`);
  - `generation/` — обёртки OpenAI (`gpt-6-luna`), Ollama (`gemma4:e2b think=False`, `qwen2.5:7b`, `llama3.1:8b`), промпты (`gen_v1..v5`, `gen_voice_kiosk`), LLM-судья;
  - `security/` — RBAC `pre_filter` (`rbac.py`), защита от prompt injection `(d_v2)` (`injection.py`);
  - `eval/` — метрики IR, точные ДИ Клоппера–Пирсона / Уилсона, парный bootstrap, поправка Холма–Бонферрони;
  - `service/` — FastAPI-сервис (`/ask`, `/ask/stream`, `/search`, `/health`, `/config`, `/`).
- `configs/` — конфигурации экспериментов, безопасности (`roles.yaml`) и замороженные версии (`configs/freeze/`):
  - `configs/freeze/requirements_venv.txt` (`.venv`),
  - `configs/freeze/requirements_venv_retrieval.txt` (`.venv-retrieval`),
  - `configs/freeze/requirements_venv_docling.txt` (`.venv-docling`),
  - `configs/freeze/ollama_models.txt` (digest моделей Ollama),
  - `configs/freeze/hf_models.json` (точные commit SHA моделей Hugging Face: `intfloat/multilingual-e5-small@614241f6...`, `BAAI/bge-reranker-v2-m3@953dc6f6...`).
- `corpus/manifest.csv` — реестр всех **42 активных** документов (`v1`: 22, `v2`: 20) с URL, метаданными и `sha256`-хешами (`0` пропусков).
- `eval/` — наборы оценки (`goldset_silver.jsonl`, `goldset_silver_v2.jsonl`, `goldset_external_v2.jsonl`, `goldset_external_v2_independent.jsonl`, `goldset_perturbed_100.jsonl`, `goldset_pilot_kk_30.jsonl`, `human_queue.jsonl`, `audit_sample.jsonl`, `judge_audit.csv`) и веб-интерфейс ручной проверки `eval/review/`.
- `scripts/` — воспроизводимые скрипты всех фаз и блоков, `run_all.py`, `verify_claims.py`, `start_kiosk_demo.ps1`, `stop_kiosk_demo.ps1`.
- `tests/` — автотесты (`51+` тестов в `.venv` и `.venv-retrieval`).
- `docs/` — отчёты, `results_final.md`, `kiosk_runbook.md`, `defense_qa.md`, `supervisor_brief.md`, черновики глав `chapter_drafts/`.

## 2. Что НЕ включено в git-артефакт и почему
1. **`corpus/raw/` (исходные PDF/DOCX, ~42 файла):** исключены из git из-за неопределённых лицензий публичных документов РК (`"public, license unspecified; research use only, do not redistribute"`). Все 42 документа идентифицированы URL и `sha256` в `corpus/manifest.csv`.
2. **`data/chunks/` и бинарные FAISS-индексы:** исключены из git (воспроизводятся из `corpus/raw/` через `rag_lab/ingest/run_ingest.py`).
3. **API-ключи (`configs/local_paths.yaml`, `.env`):** исключены из git; ключ OpenAI читается только в память через `rag_lab/secrets.py`.
4. **`results/` (промежуточные JSONL/трейсы, ~8 MB):** не коммитятся в git; снапшот сохранён вне git в `backups/rag_lab_key_artifacts_m3_start.zip`.

## 3. Как воспроизвести
```powershell
# 1. Быстрая проверка всех тестов и утверждений ($0 API)
.\.venv\Scripts\python.exe scripts/run_all.py --quick

# 2. Полное воспроизведение (требует corpus/raw/, Ollama и OPENAI_API_KEY)
.\.venv\Scripts\python.exe scripts/run_all.py --full

# 3. Запуск киоск-демо (rag_lab:8090 + AVARA thesis backend:8080 + Ollama)
.\scripts\start_kiosk_demo.ps1 -Mode local
```

## 4. Чего не хватает для 100% независимого воспроизведения
- Необходимо повторно скачать исходные файлы по URL из `corpus/manifest.csv` (6 документов v1 помечены `manual download` из-за отсутствия прямой загрузки скриптом).
- Облачные ответы `gpt-6-luna` и `openai_file_search` на стороне провайдера недетерминированы и могут со временем измениться (исторические прогоны зафиксированы в `results/`).
- Ручная верификация серебряного набора человеком (`docs/HUMAN_TODO.md`, `/final`) ещё не выполнена — статус наборов `auto_dual`.
