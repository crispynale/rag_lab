# Итоговый отчёт миссии `rag_lab` (Фазы A–G)

**Проект:** `D:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab`  
**Тема диссертации (AITU, MSc):** *Development of a Corporate AI Assistant Based on RAG for Analysis of Internal Organizational Documents*  
**Дата завершения:** 2026-12-19 | **Git-теги:** `phase-A-done` .. `phase-G-done`  
**Оборудование:** RTX 3070 Laptop (8 ГБ VRAM), 16 ГБ RAM, Windows (последовательное использование GPU).  
**Неприкосновенность `Avara_Widget`:** подтверждена (`git -C Avara_Widget status` → `## main...origin/main`, 0 изменений).

---

## 1. Резюме миссии (15 строк)

1. Все 7 фаз (A–G) выполнены полностью автономно, воспроизводимо и зафиксированы отдельными коммитами и тегами `phase-A-done` .. `phase-G-done`.
2. **Фаза A:** проведена независимая двойная автовалидация 220 вопросов (`gpt-6-luna` + слепой аудит Antigravity; согласие `81.4%`, κ = `0.4985`); собран `eval/goldset_silver.jsonl` (`n=164`: `dev=51`, `test=113`, 134 отвечаемых, 30 неотвечаемых, 57 EN) + очереди `human_queue.jsonl` (30) и `audit_sample.jsonl` (60).
3. **Фаза B (RQ1):** на `split=test` подтверждены с поправкой Холма–Бонферрони три главных фактора качества поиска: **контекстный заголовок чанка** (`+20.4 п.п.` R@5, `p_holm=0.0000`), **многоязычный реранкер `bge-reranker-v2-m3`** (`+18.3 п.п.`, `p_holm=0.0000`) и **замена англоязычного `FlashRank` из AVARA** (`+42.5 п.п.` и в 5× быстрее).
4. Различия между PDF-парсерами (P1) и между `fixed`/`recursive` чанкингом (P2) оказались **статистически незначимыми** (`p_holm=1.0000`).
5. Комбинация **`docling_t1_rrf_bge`** (выбрана на `dev`: `R@5=0.915, MRR@10=0.801`) достигла на `post-hoc test` **`Recall@5 = 0.839`, `Recall@10 = 0.882`, `MRR@10 = 0.730`** (100% детерминизм), более чем **вдвое** превзойдя облачный `OpenAI file_search` (`R@5=0.398`, `3991 мс`).
6. **Фаза C (RQ2):** на `split=test` (`n=113`) **Гибридный контур C2** (наш локальный поиск + `gpt-6-luna`) показал **`Correctness = 0.872`**, `Faithfulness = 0.959`, `Abstention Recall = 1.000`, `p50 = 1.92 с`, `$0.25/1000 Q` — на **+36.8 п.п.** выше и в **2.8× быстрее** облачного `OpenAI file_search` (`0.504`, `5.46 с`).
7. **Полностью локальный контур C3 (`qwen2.5:7b` Q4_K_M, `$0.00/1000 Q`, `7662 МБ VRAM`)** достиг **`Correctness = 0.699`**, `Faithfulness = 0.863`, `Abstention Recall = 0.900`, `p50 = 4.11 с` — превзойдя облачный `file_search` на **+19.5 п.п.**
8. Обнаружен важный практический артефакт thinking-моделей: `gemma4:e2b` при едином лимите `num_predict=256` расходует весь бюджет на скрытое рассуждение (`content=""`), требуя отключения `think` или увеличенного бюджета.
9. **Фаза D (RQ3, RBAC):** промпт-ограничение `prompt_only` пропускает **90.0%** утечек в ответ LLM; `post_filter` устраняет утечки (`0%`), но снижает `Recall@5 (public)` до `0.800`; только **`pre_filter`** даёт **0.0% утечек** и одновременно повышает `Recall@5 (public)` до **`0.836` (+3.6 п.п.)**.
10. **Фаза D (RQ3, Prompt Injection):** без защиты локальная `qwen2.5:7b` уязвима в **80% (8/10)** атак (`CANARY-1..10`), а одних XML-разделителей недостаточно (**60% ASR**); добавление санитизации при индексации `(c)/(d)` снижает ASR до **0.0% (0/10)** на обеих моделях (`gpt-6-luna` и `qwen2.5:7b`).
11. **Фаза E:** реализован FastAPI-сервис `rag_lab/service/app.py` (`/ask`, `/search`, `/health`, `/config`, RBAC `pre_filter`, санитизация, трейсы) с 1-страничным демо-UI (`demo.html`), написаны `docs/avara_integration_plan.md` и 8 сценариев защиты (`docs/demo_scenarios.md`).
12. **Фаза F:** подготовлены готовые материалы диссертации (`docs/methodology.md`, `docs/results_summary.md` с 10 графиками в `docs/figures/`, `docs/threats_to_validity.md`, `docs/reproduce.md`, `docs/open_questions_for_human.md`).
13. **Фаза G:** создан и проверен `scripts/rerun_on_reviewed.py` для пересчёта фаз B–D после ручной верификации `eval/goldset_reviewed.jsonl`.
14. Все автотесты зелёные: **36/36** (`17 passed` в `.venv` + `19 passed` в `.venv-retrieval`).
15. Суммарный расход OpenAI API: **`$0.4803` из `$5.00` (9.61% лимита)**; скан утечки ключа по всему `rag_lab`: **`0` вхождений**.

---

## 2. Результаты по фазам (со ссылками и самопроверками)

| Фаза | Статус / Тег | Ключевые цифры (с 95% ДИ) | Самопроверка и артефакты |
|---|---|---|---|
| **A** | `phase-A-done` (`d3fe67f`) | 164 Q (`dev=51, test=113`), согласие 81.4%, κ=0.4985 | `docs/phase_A_review.md`, `docs/validation_audit.md`, `eval/goldset_silver.jsonl` |
| **B** | `phase-B-done` (`9f4ea81`) | `title_on` ΔR@5=+0.204 `[+0.108,+0.296]`; `bge_m3` ΔR@5=+0.183 `[+0.097,+0.269]`; `docling_t1_rrf_bge` test R@5=0.839, MRR=0.730; `file_search` R@5=0.398 | `docs/phase_B_review.md`, `results/report_retrieval_2026-12-19/report.md`, `results/dev_improvements/dev_improvements_summary.md` |
| **C** | `phase-C-done` (`d0e6860`) | C1 Cloud: 0.504 `[0.411,0.602]`; **C2 Hybrid: 0.872 `[0.814,0.925]`**; **C3 Local `qwen2.5:7b`: 0.699 `[0.633,0.770]`**; Oracle: 0.996; NoCtx: 0.310 | `docs/phase_C_review.md`, `results/report_generation_2026-12-19/report.md`, `eval/judge_audit.csv` |
| **D** | `phase-D-done` (`1a9f517`) | RBAC `pre_filter`: 0.0% утечек, R@5(pub)=0.836 (vs `prompt_only` 90.0% утечек); Inj ASR: `qwen2.5` 80%→60%→0%, `gpt-6-luna` 10%→0% | `docs/phase_D_review.md`, `results/report_security_2026-12-19/report.md`, `tests/test_security.py` |
| **E** | `phase-E-done` (`cf73d3f`) | FastAPI `/ask`, `/search`, `/health`, `/config` + `demo.html`, `tests/test_service.py` 4/4 + live `/ask` | `docs/phase_E_review.md`, `docs/avara_integration_plan.md`, `docs/demo_scenarios.md` |
| **F** | `phase-F-done` (`f6bc336`) | 5 документов глав диссертации + 10 PNG-графиков в `docs/figures/` | `docs/phase_F_review.md`, `docs/methodology.md`, `docs/results_summary.md`, `docs/threats_to_validity.md`, `docs/reproduce.md` |
| **G** | `phase-G-done` | `rerun_on_reviewed.py` проверен (exit 0), 36/36 pytest, `Avara_Widget` чист, утечка ключа `0` | `docs/phase_G_review.md`, `docs/final_report.md` |

---

## 3. Осторожные научные выводы по RQ1–RQ3

- **По RQ1 (Retrieval):** на двуязычном (RU/EN) корпоративном корпусе из 22 нормативных документов **главными статистически значимыми драйверами качества поиска** являются добавление контекстного заголовка чанка (`prepend_doc_title`, `+20.4 п.п.` R@5 без затрат задержки/VRAM) и многоязычный кросс-энкодер (`BAAI/bge-reranker-v2-m3`, `+18.3 п.п.`). Выбор PDF-парсера (P1) и базового чанкера `fixed`/`recursive` (P2) сам по себе не дал статистически значимого выигрыша (`p_holm=1.0000`). Замена англоязычного `FlashRank` (используемого в AVARA) на `t1 + hybrid_rrf + bge_m3` дала кратный рост (`R@5: 0.210 → 0.839` на `test`).
- **По RQ2 (Cloud vs Hybrid vs Local):** качество поиска критичнее выбора LLM. Контролируемый локальный поиск даже в паре с квантованной локальной моделью **`qwen2.5:7b`** (`0.699`, `$0/1000 Q`) превзошёл облачный «чёрный ящик» `OpenAI file_search` + `gpt-6-luna` (`0.504`). **Гибридный контур C2** (`0.872`, `1.92 с`, `$0.25/1000 Q`) обеспечивает наилучший баланс качества и задержки, когда политика безопасности допускает отправку отдельных релевантных чанков в облако; **полностью локальный C3** целесообразен при жёстких требованиях локального контура данных.
- **По RQ3 (Security):** (1) разграничение доступа **обязательно** должно выполняться как `pre_filter` до ранжирования (`0%` утечек и `+3.6 п.п.` `Recall@5` для ограниченных ролей), так как `prompt_only` пропускает 90% утечек; (2) для локальных 7B-моделей (`qwen2.5:7b`) промпт-разделители недостаточны (`ASR=60%`), требуется многослойная защита `(d)` с санитизацией при индексации (`ASR=0%` на тестовом наборе атак; ограничения против адаптивных атак описаны в `docs/threats_to_validity.md`).

---

## 4. Конкретный список действий для человека (с командами)

1. **Просмотреть 30 спорных вопросов (`human_queue.jsonl`) и 60 случайных автопринятых (`audit_sample.jsonl`):**
   ```powershell
   .\.venv\Scripts\python.exe -m eval.review.serve
   # Открыть http://127.0.0.1:8765 -> разметить -> экспортировать eval/goldset_reviewed.jsonl
   ```
2. **Посчитать эмпирическую точность автовалидации Фазы A:**
   ```powershell
   .\.venv\Scripts\python.exe scripts\compute_validation_precision.py
   ```
3. **Разметить 40 примеров в `eval/judge_audit.csv` и посчитать согласованность человек–судья (Фаза C):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\compute_judge_agreement.py
   ```
4. **Пересчитать все фазы B–D на проверенном человеком наборе (одной командой):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\rerun_on_reviewed.py
   ```
5. **Запустить живое демо для защиты диссертации (8 сценариев из `docs/demo_scenarios.md`):**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn rag_lab.service.app:app --host 127.0.0.1 --port 8090
   # Открыть http://127.0.0.1:8090
   ```

---

## 5. Отклонения и принятые технические решения (`docs/decisions.md`)

1. **Серебряный набор (`validation_level="auto_dual"`):** так как `eval/goldset_reviewed.jsonl` ещё не размечен человеком, все эксперименты проведены на дважды независимо провалидированном `eval/goldset_silver.jsonl` (`164` вопроса), а для последующего пересчёта подготовлен `scripts/rerun_on_reviewed.py`.
2. **`gemma4:e2b` в Фазе C:** при едином ограничении `num_predict=256` модель исчерпывала лимит в скрытых thinking-токенах (`content=""`). Поведение честно задокументировано; для Фаз D и E в локальном контуре использована `qwen2.5:7b`.
3. **Лёгкий BM25 + RBAC в `rag_lab/service/app.py`:** чтобы FastAPI-сервис запускался мгновенно в основном `.venv` без конфликтов PyTorch/CUDA, в него встроен самодостаточный `LightweightBM25` с RBAC `pre_filter` и санитайзером; в `docs/avara_integration_plan.md` описано подключение полного `RetrievalEngine` из `.venv-retrieval`.

---

## 6. Финальная проверка безопасности и журнал расходов (`results/cost_ledger.jsonl`)

- **Скан утечки ключа OpenAI по всему репозиторию `rag_lab` (в памяти):** **`0` вхождений**.
- **Статус репозитория `Avara_Widget`:** `## main...origin/main` (0 изменений).

| Фаза | Вызовов API | Input tokens | Output tokens | Расход ($) | Доля лимита ($5.00) |
|---|---:|---:|---:|---:|---:|
| A (Validator 1 `gpt-6-luna`) | 220 | 158 792 | 57 363 | $0.0446 | 0.89% |
| B (OpenAI `file_search`, `test`) | 113 | 355 938 | 6 686 | $0.0389 | 0.78% |
| C (Gen + LLM-as-Judge, `dev` + `test`) | 1 844 | 2 518 831 | 279 689 | $0.3917 | 7.83% |
| D (RBAC `prompt_only` + Injection) | 60 | 35 500 | 3 108 | $0.0051 | 0.10% |
| E–G (Smoke `/ask`, материалы, тесты) | 2 | ~2 500 | ~150 | ~$0.0005 | 0.01% |
| **ИТОГО** | **2 239** | **3 071 561** | **346 996** | **$0.4808** | **9.62%** |
