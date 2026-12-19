# Набросок научной статьи для конференции (`paper_outline.md`)

**Предлагаемое название:** *Retrieval Matters More Than LLM Size: Controlled Ablations, External Validation, and Defense-in-Depth for Multilingual Corporate RAG on Consumer 8 GB GPUs*  
**Целевой формат:** 6–8 страниц IEEE/ACM (например, SIST / IEEE AITU / ACL Industry / EMNLP Industry / SIGIR Applied).

1. **Abstract (150–200 слов):** постановка задачи двуязычного (RU/EN) корпоративного RAG на 42 реальных документах РК, 3 главных количественных результата: (1) `prepend_doc_title` + `bge-reranker-v2-m3` удваивают `Recall@5` против `OpenAI file_search` (`0.839` vs `0.398`, внешняя проверка v2 `0.956`); (2) локальная 7B Q4-модель на 8 ГБ GPU (`0.699`) обходит облачный `file_search` (`0.504`) при \$0 API; (3) `pre_filter` RBAC (`0%` утечек vs `90%` у `prompt_only`) + многослойная защита от инъекций (`0%` ASR на 80 атаках при `0%` FP).
2. **Introduction:** разрыв между учебными RAG-демо и корпоративными требованиями (многоязычие, права доступа, prompt injection, бюджетные GPU).
3. **Methodology & Hardened Benchmark:** 42-документный корпус (v1 + v2), двойная автовалидация (`351` Q), 3× `no_context` трудное подмножество (`n=66`), слепой второй судья другой семьи (количественный замер self-preference bias `+0.07..+0.11`).
4. **RQ1 — Controlled Ablations & External Generalization:** Таблица P1–P7 с `p_holm` + Таблица внешней проверки на 20 невидимых документах v2. **Главный рисунок 1:** `fig_P3_prepend_title.png` + `fig_P7_baseline_vs_best.png`.
5. **RQ2 — Cloud vs Hybrid vs Local 8 GB Contour:** Full vs Hard subset, 4 локальные модели (3B–8B), профилирование CPU/GPU размещения и исправление thinking-модели `gemma4:e2b` (`think=False`). **Главный рисунок 2:** `phase_c_quality_vs_latency.png`.
6. **RQ3 — RBAC & Prompt Injection Defense-in-Depth:** 150 кросс-ролевых запросов + 80 атак 8 категорий (включая казахский и вежливые инъекции без триггерных слов, где одиночный regex провалился на 90%). **Главный рисунок 3:** `phase_d_rbac_leakage.png` + `phase_d_injection_asr.png`.
7. **Error Analysis, Robustness & Kiosk Voice Mode:** транслит (`+45 п.п.`), кросс-язычность (`+43.8 п.п.` с оговоркой про моноязычный штраф), пилотный казахский (`R@5=0.633`), `gen_voice_kiosk` (`-36%` задержки, 97.4% ≤180 симв.).
8. **Threats to Validity & Conclusion:** честное обсуждение `auto_dual`, адаптивного противника и ограничений 8 ГБ VRAM.
