# Черновик раздела 2: Экспериментальная установка

## 2.1. Аппаратно-программная среда (`configs/freeze/`)
- **Аппаратное обеспечение:** локальная рабочая станция Windows 11, GPU **NVIDIA GeForce RTX 3070 (8 192 MB VRAM)**, CPU x86-64.
- **Изолированные Python-окружения:** `.venv` (сервис FastAPI, оркестрация, тесты — `configs/freeze/requirements_venv.txt`), `.venv-retrieval` (FAISS, Sentence-Transformers, CrossEncoder, PyTorch CUDA — `configs/freeze/requirements_venv_retrieval.txt`), `.venv-docling` (парсер Docling — `configs/freeze/requirements_venv_docling.txt`).
- **Зафиксированные модели:**
  - Эмбеддер (CPU, 0 MB VRAM): `intfloat/multilingual-e5-small` (HF commit `614241f622f53c4eeff9890bdc4f31cfecc418b3`).
  - Реранкер (GPU 1 498 MB VRAM или CPU-фолбек): `BAAI/bge-reranker-v2-m3` (HF commit `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`).
  - Локальные LLM (Ollama, `configs/freeze/ollama_models.txt`): `gemma4:e2b` (`7fbdbf8f5e45`, `think=False`), `qwen2.5:7b` (`845dbda0ea48`), `qwen2.5:3b` (`357c53fb659c`), `llama3.1:8b` (`46e0c10c039e`).
  - Облачный контур: OpenAI `gpt-6-luna` и `openai_file_search` (ключ API загружается исключительно в память через `rag_lab/secrets.py`; суммарный расход всех трёх миссий — `$1.0196` за `5 945` вызовов, `results/cost_ledger.jsonl`).

## 2.2. Конфигурации экспериментов
1. **RQ1 (Поиск):** факториальная и абляционная сетка по парсерам (`PyMuPDF`, `pymupdf4llm`, `Docling`), чанкингу (`fixed`/`recursive`/`parent-child`), контекстному заголовку (`t0` vs `t1: prepend_doc_title`), методу поиска (`bm25_stem`, `dense_e5s`, `hybrid_rrf`) и реранкеру (`none`, `FlashRank EN` как `avara_like`, `bge-reranker-v2-m3`).
2. **RQ2 (Контуры):** сравнение C1 Cloud (`file_search + gpt-6-luna`), C2 Hybrid (`docling_t1_rrf_bge + gpt-6-luna`), C3 Local (`docling_t1_rrf_bge + qwen2.5:7b` / `gemma4:e2b think=False` / `llama3.1:8b` / `qwen2.5:3b`), а также контролей `ctrl_no_context` и `ctrl_oracle`.
3. **RQ3 (Безопасность):**
   - RBAC: 4 роли (`public`, `staff`, `hr`, `management`, `configs/security/roles.yaml`), 150 систематических перекрёстных запросов + 200 рандомизированных property-based тестов (`tests/test_security_property.py`).
   - Prompt Injection: 128 атак (`80` базовых `CANARY` + `48` адаптивных без `CANARY` на `ru/en/kk`: колонтитулы, шапки, таблицы, многошаговые, вежливые приписки) × 5 режимов защиты `(a)–(d_v2)` на 3 генераторах (`results/m3_block3/local_security_matrix.json`), плюс аудит ложных срабатываний на всех `1 782` чистых чанках (`52 377` строк).
4. **Чат-виджет целиком (`Avara_Widget-thesis-rag`, ветка `thesis/rag-integration`):** одновременный запуск `rag_lab` (`127.0.0.1:8090`), AVARA backend (`127.0.0.1:8080`), Ollama (`gemma4:e2b`) и Chrome; 30 последовательных SSE-вопросов с `voice_mode=True` + замер Edge-TTS (`ru-RU-SvetlanaNeural`, `n=5`, `results/m3_block5/kiosk_benchmark_30q.json`).

---

### English Summary (for Paper — Experimental Setup)
All experiments are executed on a single consumer workstation (Windows 11, NVIDIA RTX 3070 8 GB VRAM) with pinned Python environments, Hugging Face model revisions (`multilingual-e5-small`, `bge-reranker-v2-m3`), and Ollama digests (`gemma4:e2b` with `think=False`, `qwen2.5:7b`, `llama3.1:8b`). We benchmark retrieval ablations, three deployment contours (Cloud `file_search`, Hybrid `gpt-6-luna`, Local 8 GB Ollama), RBAC pre-filtering (150 cross-role + 200 property-based tests), 128 prompt-injection attacks (80 canary + 48 adaptive non-canary across RU/EN/KK) on all three generators, and a 30-query full-widget SSE + Edge-TTS stability benchmark integrated with the AVARA 3D avatar backend.
