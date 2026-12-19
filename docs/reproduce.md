# Воспроизведение экспериментов `rag_lab`

Все эксперименты в данном репозитории детерминированы (фиксированные `seed=42`, `corpus_version`, `goldset_sha256`, `config_hash` и git-теги `phase-A-done` .. `phase-G-done`).

---

## 1. Окружения и зависимости

Проект использует три изолированных виртуальных окружения Python 3.11 (чтобы избежать конфликтов версий PyTorch/Docling/FastAPI):
- `.venv` — инвентаризация, ingest (`PyMuPDF`, `python-docx`), OpenAI API, FastAPI-сервис, оркестрация фаз C/D/G.
- `.venv-retrieval` — PyTorch `cu126`, `sentence-transformers`, `faiss-cpu`, `rank-bm25`, `snowballstemmer`, `flashrank`, `matplotlib`, `pytest`.
- `.venv-docling` — `docling` + PyTorch `cu126`.

**Требования к GPU:** NVIDIA RTX 3070 Laptop (8 ГБ VRAM) или аналогичная. **Важно:** процессы поиска (`.venv-retrieval`) и локальной генерации (`Ollama`) запускаются строго последовательно и никогда не делят VRAM одновременно.

**Ключ OpenAI:** хранится вне репозитория (читается в памяти через `rag_lab/secrets.py` из переменной окружения `OPENAI_API_KEY` или gitignored-файла `configs/local_paths.yaml`). В файлы, логи и git ключ не записывается.

**Локальные модели Ollama (для Фаз C и D):**
```powershell
ollama pull qwen2.5:7b
ollama pull gemma4:e2b
```

---

## 2. Полный цикл воспроизведения по фазам

Все команды выполняются из корня `rag_lab`:

### Инвентаризация и ingest (22 активных документа)
```powershell
.\.venv\Scripts\python.exe scripts\inventory.py
.\.venv\Scripts\python.exe -m rag_lab.ingest.run_ingest --config configs\ingest_c22_pymupdf_text_recursive_t1.yaml
```

### Фаза A — Автоматическая двойная валидация золотого набора (Silver Goldset)
```powershell
.\.venv\Scripts\python.exe scripts\run_validator1.py
.\.venv\Scripts\python.exe scripts\build_silver_goldset.py
```
Артефакты: `eval/goldset_silver.jsonl`, `eval/human_queue.jsonl`, `eval/audit_sample.jsonl`, `docs/validation_audit.md`.

### Фаза B — RQ1: Подбор на `dev`, подтверждающие P1–P7, контроли и улучшения
```powershell
# 1. Подбор гиперпараметров (ТОЛЬКО split=dev)
.\.venv-retrieval\Scripts\python.exe scripts\tune_on_dev.py --goldset eval\goldset_silver.jsonl

# 2. Подтверждающие сравнения P1–P7 на split=test + отчёт с поправкой Холма–Бонферрони и графиками
.\.venv-retrieval\Scripts\python.exe scripts\run_experiments.py --plan configs\experiments\exp_plan_v1.yaml --goldset eval\goldset_silver.jsonl

# 3. Контрольные бейзлайны (random, title-only BM25, oracle) и OpenAI file_search
.\.venv-retrieval\Scripts\python.exe scripts\run_control_baselines.py --goldset eval\goldset_silver.jsonl
.\.venv\Scripts\python.exe scripts\run_openai_file_search.py --goldset eval\goldset_silver.jsonl --split test --out-dir results\silver_test_openai_file_search

# 4. Dev-улучшения (размеры чанков, parent-child, e5-base, t1+bge_m3) + 1 post-hoc прогон на test + проверка детерминизма
.\.venv-retrieval\Scripts\python.exe scripts\run_dev_improvements.py --goldset eval\goldset_silver.jsonl
```

### Фаза C — RQ2: Генерация (Cloud vs Hybrid vs Local) и LLM-as-Judge
```powershell
.\.venv\Scripts\python.exe scripts\run_phase_c_generation.py --best-ingest c22_pymupdf_text_recursive_400_60_t1 --best-retrieval configs\retrieval\hybrid_rrf_bge.yaml --ollama-models qwen2.5:7b gemma4:e2b
.\.venv-retrieval\Scripts\python.exe scripts\plot_phase_c_d.py --phase-c-json results\report_generation_2026-12-19\generation_summary.json
```
*(При использовании другого ingest/retrieval укажите их в `--best-ingest` и `--best-retrieval`.)*

### Фаза D — RQ3: Контроль доступа (RBAC) и Prompt Injection
```powershell
.\.venv\Scripts\python.exe scripts\run_phase_d_security.py --ingest-run c22_pymupdf_text_recursive_400_60_t1 --retrieval-cfg configs\retrieval\hybrid_rrf.yaml --ollama-model qwen2.5:7b
.\.venv-retrieval\Scripts\python.exe scripts\plot_phase_c_d.py --phase-d-json results\report_security_2026-12-19\security_results.json
```

### Фаза E — Сервис FastAPI и демо-страница
```powershell
.\.venv\Scripts\python.exe -m uvicorn rag_lab.service.app:app --host 127.0.0.1 --port 8090
# Открыть в браузере: http://127.0.0.1:8090
```

### Автотесты
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_security.py tests\test_service.py -q
.\.venv-retrieval\Scripts\python.exe -m pytest tests\ -q
```

### Фаза G — Пересчёт после ручного ревью человеком
```powershell
# 1. Запустить веб-интерфейс ревью (разметка human_queue.jsonl и audit_sample.jsonl)
.\.venv\Scripts\python.exe -m eval.review.serve
# 2. После экспорта eval/goldset_reviewed.jsonl выполнить пересчёт всех фаз B/C/D:
.\.venv\Scripts\python.exe scripts\rerun_on_reviewed.py
# 3. Оценить точность автовалидации (Фаза A) и согласованность судьи (Фаза C):
.\.venv\Scripts\python.exe scripts\compute_validation_precision.py
.\.venv\Scripts\python.exe scripts\compute_judge_agreement.py
```
