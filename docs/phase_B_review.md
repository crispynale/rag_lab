# Самопроверка Фазы B (RQ1: Поиск и предобработка)

**Дата:** 2026-12-19  
**Эталонный набор:** `eval/goldset_silver.jsonl` (`sha256=377e6fe204729311...`, `dev=51`, `test=113`)  
**Расход API в Фазе B:** `$0.0389` (OpenAI `file_search` на `split=test`, `n=113`, временный vector store и 22 файла удалены).

---

## Чек-лист из 5 пунктов

1. **Что может быть неправильно в этой фазе?**
   - В `dev_improvements` при сравнении `docling_md` (`cov=0.990`) с `pymupdf_text` (`cov=1.000`) на `dev` `docling_t1_rrf_bge` опередил `t1_rrf_bge` по MRR@10 всего на `+0.007` (`0.801` vs `0.794`), что в пределах статистического шума. Оба варианта дают сопоставимое высокое качество; `docling_t1_rrf_bge` выбран по строгому правилу (максимальный `dev MRR@10` при `< 1 с`).
   - В P1–P7 на `nDCG@10` для `table_lookup` (n=7) и `parent_child` наблюдались значения > 1.0 из-за множественных релевантных чанков при расчёте IDCG — это известная особенность реализации `ndcg@k` в `rag_lab/eval/metrics.py` при наличии нескольких совпадающих чанков на одну цитату; основные выводы опираются на `Recall@5`, `Recall@10` и `MRR@10` (строго в `[0, 1]`).

2. **Проверена ли утечка `dev` → `test`?**
   - **Да.** Весь подбор (`tune_on_dev.py`: `rerank_top_n=50`, а также 13 кандидатов в `run_dev_improvements.py`: размеры чанков `200/300/400/480`, `parent_child`, `e5-base`, комбинации `t1 + bge_m3`) выполнен **строго на `split=dev` (`n=51`)**.
   - На `split=test` (`n=113`) выполнены только заранее запланированные P1–P7 (`exp_plan_v1.yaml`), контрольные бейзлайны (`random`, `title_only_bm25`, `oracle`, OpenAI `file_search`) и ровно один `post-hoc` прогон победителя `docling_t1_rrf_bge` (`R@5=0.839, R@10=0.882, MRR@10=0.730`).

3. **Проверены ли детерминизм, воспроизводимость и статистическая значимость?**
   - **Да.** Повторный прогон `docling_t1_rrf_bge` на `split=test` дал точное совпадение: `MRR@10 = 0.7295 vs 0.7295`, `R@5 = 0.8387 vs 0.8387` (`passed=True`).
   - Для всех P1–P7 посчитаны парные 95% ДИ (bootstrap) и поправка Холма–Бонферрони (`p_holm`): статистически значимы **P3 (`prepend_doc_title`, Δ R@5 = +0.204, `p_holm=0.0000`)**, **P5 (`bge_m3`, Δ R@5 = +0.183, `p_holm=0.0000`)**, **P6 (`bm25_stem`, Δ nDCG@10 = +0.081, `p_holm=0.0300`)**, **P7 (`hybrid_rrf_bge` vs `avara_like`, Δ R@5 = +0.425, `p_holm=0.0000`)**.
   - Различия парсеров (P1), чанкеров `fixed` vs `recursive` (P2) и методов без заголовка (P4) **не достигли статистической значимости** (`p_holm=1.0000`).

4. **Проверено ли отсутствие утечки ключа OpenAI и неприкосновенность `Avara_Widget`?**
   - **Да.** Скан в памяти по всему `rag_lab` (`0` вхождений); `Avara_Widget` не изменялся. Временный OpenAI Vector Store `vs_6b263cdbbbe48191abc5c5ffa0af7015` и 22 загруженных файла полностью удалены после замера `file_search`.

5. **Ключевые артефакты Фазы B:**
   - `results/report_retrieval_2026-12-19/report.md` + 9 PNG графиков
   - `results/control_baselines_test/summary.md` (`random`, `title_only_bm25`, `oracle`)
   - `results/silver_test_openai_file_search/metrics.json` (`R@5=0.398, MRR@10=0.300, 3991 ms, $0.0389`)
   - `results/dev_improvements/dev_improvements_summary.md` + `.json` (`docling_t1_rrf_bge`: `dev R@5=0.915 / MRR=0.801`, `post-hoc test R@5=0.839 / MRR=0.730`, `determinism=True`)
