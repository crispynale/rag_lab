# rag_lab

Исследовательский и инженерный проект магистерской диссертации:
**«Development of a Corporate AI Assistant Based on RAG for Analysis of Internal Organizational Documents»** (релиз `thesis-v1.3`).

Репозиторий содержит воспроизводимый корпоративный многоязычный RAG-конвейер (RU / EN / KK), экспериментальную базу оценки (RQ1–RQ3), защиту от prompt-инъекций и RBAC-контроль доступа, а также локальный FastAPI-сервис (`rag_lab/service/app.py`), интегрированный с чат-виджетом **AVARA** (`Avara_Widget`).

## Основные возможности

- **Гибридный поиск с реранкингом**: `BM25 + multilingual-e5-large + bge-reranker-v2-m3` с прогревом при старте сервиса и автоматическим выбором GPU/CPU-реранкера.
- **Три контура развёртывания**:
  - `local` — полностью локальный поиск и генерация через Ollama (`gemma4:e2b` по умолчанию, `think=False`, также поддерживается `qwen2.5:7b` и любая установленная модель Ollama);
  - `hybrid` — локальный поиск + облачная генерация OpenAI;
  - `cloud` — облачная генерация и сравнение с `file_search`.
- **RBAC и безопасность**: строгий предфильтр по ролям (`public`, `staff`, `hr`, `management`), многоуровневая защита от prompt-инъекций (`d_v2`) и отказоустойчивый порог воздержания от ответа (abstention gate).
- **Загрузка новых документов в реальном времени**: эндпоинт `POST /admin/upload` (только для ролей `hr` и `management`) с санитизацией чанков, доиндексацией в живой BM25-индекс и сохранением в `corpus/raw/uploads/uploaded_docs.jsonl`.
- **Интеграция с AVARA Widget + встроенный веб-интерфейс**: единый батник `run_thesis_widget.bat` и автономная демо-страница `http://127.0.0.1:8090/`.

## Интерфейс и возможности

### Панель управления, RBAC-сценарии и загрузка документов (`http://127.0.0.1:8090/`)
![Интерфейс rag_lab — сценарии RBAC, выбор контура и модели, загрузка документов](docs/screenshots/01_demo_rag_answer.png)

- Быстрые пресеты проверки (RU / EN / транслит, отказ вне корпуса OOC, RBAC DENY / ALLOW).
- Выбор роли пользователя (`public` / `staff` / `hr` / `management`), контура генерации (`local` / `hybrid` / `cloud`), глубины контекста (`top_k`) и локальной модели Ollama (`gemma4:e2b`, `qwen2.5:7b` и др.).
- Переключатели защиты (`Санитизация + Output Guard`, `Режим защиты` с 5-секундным тайм-аутом TTS, демо утечки без защиты).
- Карточка админ-загрузки документов (`PDF`, `DOCX`, `TXT`, `MD`) с выбором уровня доступа и автоматической санитизацией `d_v2`.

### Найденные фрагменты с метаданными, ролью и оценкой реранкера
![Найденные фрагменты контекста с оценкой реранкера и страницами](docs/screenshots/02_demo_live_answer.png)

## Структура репозитория

- `rag_lab/ingest/` — конфигурируемый ingest-пайплайн (`parsers.py`, `cleaning.py`, `chunkers.py`, `run_ingest.py`).
- `rag_lab/retrieval/` — гибридный ретривер (BM25 + dense + RRF + cross-encoder reranker).
- `rag_lab/security/` — RBAC-фильтрация и санитизация чанков (`d_v2`).
- `rag_lab/service/` — FastAPI-сервис (`app.py`, `/ask`, `/health`, `/admin/upload`, `/demo`) и современный UI (`demo.html`).
- `rag_lab/secrets.py` — безопасная загрузка API-ключей в памяти (ключи никогда не записываются в репозиторий и логи).
- `corpus/manifest.csv` — реестр документов корпуса (`active` / `excluded` / `failed_download`; исходные файлы в `corpus/raw/` исключены через `.gitignore`).
- `eval/` — эталонные и проверенные наборы (`goldset_final_auto.jsonl`, `validation_level="auto_triple"`).
- `configs/` — YAML-конфигурации ингеста и экспериментов.
- `scripts/` — скрипты запуска экспериментов (`run_all.py`), проверки утверждений (`verify_claims.py`), демо-сценариев (`run_demo_scenarios.py`) и запуска виджета.
- `docs/` — сводка к защите ([DEFENSE_START_HERE.md](docs/DEFENSE_START_HERE.md)), итоговые результаты ([results_final.md](docs/results_final.md)), руководство по запуску ([widget_runbook.md](docs/widget_runbook.md)), отчёты по безопасности и автономный резервный показ ([demo_fallback.html](docs/demo_fallback.html)).
- `tests/` — модульные и сервисные тесты (`pytest`).

## Быстрый старт (Windows)

### 1. Запуск всего стека одной командой (Ollama + `rag_lab` + AVARA Widget)
Двойной клик или в терминале:
```bat
run_thesis_widget.bat
```
Скрипт проверяет/поднимает Ollama (`gemma4:e2b`), запускает `rag_lab` на `http://127.0.0.1:8090`, бэкенд AVARA на `http://127.0.0.1:8080` и фронтенд виджета на `http://127.0.0.1:5173`.

### 2. Автономный запуск только сервиса `rag_lab`
```powershell
.\.venv-retrieval\Scripts\python.exe -m uvicorn rag_lab.service.app:app --host 127.0.0.1 --port 8090
```
Веб-интерфейс и загрузка документов доступны по адресу `http://127.0.0.1:8090/`.

### 3. Проверки и воспроизводимость
```powershell
# Юнит-тесты основного окружения (.venv)
.\.venv\Scripts\python.exe -m pytest -q

# Юнит-тесты retrieval-окружения (.venv-retrieval)
.\.venv-retrieval\Scripts\python.exe -m pytest -q

# Проверка согласованности всех метрик и утверждений в docs/
.\.venv\Scripts\python.exe scripts/verify_claims.py

# Быстрая перепроверка воспроизводимости
.\.venv\Scripts\python.exe scripts/run_all.py --quick
```

## Безопасность и лицензирование данных

- **Секреты и ключи**: `.env`, `*.key`, `*.pem` и локальные конфигурации строго исключены через `.gitignore`. При использовании облачного API ключ OpenAI читается исключительно в памяти через `rag_lab/secrets.py`.
- **Корпус документов**: исходные документы корпуса (`corpus/raw/`), чанки (`data/chunks/`) и индексы (`data/index/`) не коммитятся в git (`research use only, do not redistribute`, см. `corpus/manifest.csv` и [docs/ARTIFACT.md](docs/ARTIFACT.md)).
