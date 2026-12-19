# Обзор Блока 1 (Миссия 3): Статистическая гигиена

**Статус:** ВЫПОЛНЕНО  
**Расход API:** `$0.0000` (нарастающий итог M3: `$0.0000` / `$5.00`)

## Что сделано
1. **Точные биномиальные ДИ (Клоппер–Пирсон и Уилсон):**
   - В `rag_lab/eval/metrics.py` реализованы `clopper_pearson_ci`, `wilson_ci` (без внешних зависимостей) и `holm_bonferroni`.
   - `bootstrap_ci` автоматически применяет точный интервал Клоппера–Пирсона для бинарных долей `{0, 1}`, исключая вырожденные `[0, 0]` и `[1, 1]`.
   - Пересчитаны `results/m2_block5/security_hardening_results.json`, `results/m2_block1/unans_kind_v2_eval.json`, `results/m2_block2/external_validation_results.json`; перегенерированы графики `docs/figures/phase_d_injection_asr.png` и `docs/figures/phase_d_rbac_leakage.png` с асимметричными планками погрешностей Клоппера–Пирсона.
   - Ключевые обновлённые интервалы: `0/80` инъекций → `0.0% [0.0%, 4.5%]`; `0/150` RBAC → `0.0% [0.0%, 2.4%]`; `in_corpus_hard` (`n=16`): `gpt-6-luna 10/16 = 62.5% [35.4%, 84.8%]`, `qwen2.5:7b 15/16 = 93.8% [69.8%, 99.8%]`.
2. **Починен парный bootstrap внешней проверки + поправка Холма:**
   - Исправлена причина `n=0` в `compare_runs` и `scripts/m2_b2_external_validation.py` (отсутствовал ключ `answerable=True` и нормализация `q_id`).
   - Пересчитаны все 4 парных сравнения на `v2_external` (`n=68`, 2000 ресэмплов): все значимы после поправки Холма (`title_effect ΔR@5=+0.132, p_holm=0.010`; `reranker_effect ΔR@5=+0.162, p_holm=0.010`; `frozen_v1 vs center ΔR@5=+0.309, p_holm<0.001`; `frozen_v1 vs avara ΔR@5=+0.500, p_holm<0.001`).
   - Сохранены повопросные результаты в `results/m3_block1/external_validation_per_q.json`.
3. **Синхронизирован журнал расходов и усилен `verify_claims.py`:**
   - В `rag_lab/cost_ledger.py` добавлена функция `summarize_ledger()` (`49` записей / `4,682` фактических API-вызовов / `$0.8955`) и обновлён лимит Миссии 3 (`$5.00`, порог остановки 80% = `$4.00` поверх `$0.8955`).
   - Добавлены 8 юнит-тестов `tests/test_statistical_hygiene.py` (`8/8 PASSED`).
   - `scripts/verify_claims.py` расширен проверками точных ДИ, парного `n=68 + p_holm` и журнала расходов.
4. Подготовлен разбор Красной команды `docs/red_team_m3_1.md`.
