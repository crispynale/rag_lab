# rag_lab

Исследовательский проект для экспериментальной части магистерской диссертации:
**«Development of a Corporate AI Assistant Based on RAG for Analysis of Internal Organizational Documents»**.

Отдельный репозиторий для формирования открытого корпуса корпоративных документов (RU/EN/KK), инвентаризации и воспроизводимых экспериментов с конфигурациями RAG-пайплайна.

## Структура

- `corpus/manifest.csv` — реестр документов корпуса (`status`: `active` / `excluded` / `failed_download`, коммитится).
- `corpus/raw/` — локальные копии скачанных файлов (в `.gitignore`).
- `scripts/inventory.py` — вежливое скачивание, подхват ручных файлов и техническая проверка PDF.
- `scripts/docling_compare.py` — сравнение Docling vs PyMuPDF vs pdfplumber (запуск в `.venv-docling`).
- `rag_lab/ingest/` — конфигурируемый ingest-пайплайн (`parsers.py`, `cleaning.py`, `chunkers.py`, `run_ingest.py`).
- `configs/` — YAML-конфигурации прогонов ingest (`ingest_baseline.yaml`, `ingest_pymupdf4llm_recursive.yaml`, `ingest_docling_recursive.yaml`).
- `data/chunks/<run_id>/` — результаты прогонов (`chunks.jsonl`, `run_config.yaml`, `run_meta.json`, `ingest_stats.md`, в `.gitignore`).
- `tests/` — быстрые юнит-тесты (`pytest`).
- `reports/` — отчёты инвентаризации и сэмплы Docling.
- `docs/experiment_log.md` — журнал экспериментов.

## Команды запуска (Windows PowerShell)

```powershell
# 1. Активация основного окружения
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Инвентаризация корпуса (подхватывает также файлы, положенные вручную в corpus/raw/<doc_id>.pdf)
python scripts/inventory.py

# 3. Запуск ingest по конфигурации
python -m rag_lab.ingest.run_ingest --config configs/ingest_baseline.yaml
python -m rag_lab.ingest.run_ingest --config configs/ingest_pymupdf4llm_recursive.yaml

# 4. Запуск сетки прогонов (3 парсера × 2 чанкера, единая очистка 0.12)
foreach ($c in @(
  "configs/grid_pymupdf_text_fixed.yaml",
  "configs/grid_pymupdf_text_recursive.yaml",
  "configs/grid_pymupdf4llm_md_fixed.yaml",
  "configs/grid_pymupdf4llm_md_recursive.yaml",
  "configs/grid_docling_md_fixed.yaml",
  "configs/grid_docling_md_recursive.yaml"
)) { python -m rag_lab.ingest.run_ingest --config $c }

# 5. Быстрые юнит-тесты
pytest -v tests/test_ingest.py

# 6. Генерация черновика золотого набора (v1.1)
python scripts/make_goldset_draft.py --config configs/goldset_draft.yaml --pilot 8
python scripts/make_goldset_draft.py --config configs/goldset_draft.yaml

# 7. Локальная страница ревью золотого набора (без внешних зависимостей)
python -m eval.review.serve
# Откройте http://127.0.0.1:8765 в браузере (горячие клавиши A/R/E/N/P/F, экспорт eval/goldset_reviewed.jsonl)

# 8. Запуск плана экспериментов P1–P7 (окружение .venv-retrieval)
# Зафиксировать SHA-256 проверенного набора и прогнать подтверждающие сравнения (split=test):
.\.venv-retrieval\Scripts\python.exe scripts/run_experiments.py --plan configs/experiments/exp_plan_v1.yaml --goldset eval/goldset_reviewed.jsonl --freeze
# Отладочный прогон на smoke_goldset.jsonl:
.\.venv-retrieval\Scripts\python.exe scripts/run_experiments.py --plan configs/experiments/exp_plan_v1.yaml --goldset eval/smoke_goldset.jsonl --debug

# 9. Облачная базовая линия OpenAI file_search (Responses API, временный vector store с автоудалением)
.\.venv\Scripts\python.exe -m rag_lab.baselines.openai_file_search --goldset eval/goldset_reviewed.jsonl --split test --exp-id openai_file_search_test
```

## Примечание по данным и облачному API (OpenAI `file_search`)

Документы корпуса взяты из открытых публичных источников с пометкой `research use only, do not redistribute` (см. `corpus/manifest.csv`). Передача документов в OpenAI Files / Vector Stores API выполняется **исключительно в рамках воспроизводимого эксперимента** по сравнению облачного и локального RAG; создаваемый vector store является временным и автоматически удаляется вместе со всеми загруженными файлами в блоке `finally` сразу после завершения прогона.

> **Методологическое замечание по сравнению с `file_search`:** фрагментные (chunk-level) метрики сильно зависят от стратегии и размера нарезки чанков (у OpenAI `file_search` используется внутренний чанкинг, отличающийся от наших 400-токенных чанков). Поэтому при сопоставлении разных RAG-систем **документный (файловый) уровень (`document_level` / `doc_recall@k`) является более честным и сопоставимым**, а в `metrics.json` базовой линии оба уровня и средняя длина фрагментов в токенах `e5` приводятся рядом.
