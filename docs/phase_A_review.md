# Самопроверка Фазы A (`phase-A-done`)

## 1. Утверждения и подтверждающие файлы
- Из 220 черновых вопросов (`eval/goldset_draft.jsonl`, не изменён) двойной независимой валидацией (`eval/validation/validator1.jsonl` = `gpt-6-luna`, `eval/validation/validator2.jsonl` = Antigravity слепо) и программными проверками (`eval/validation/programmatic_checks.jsonl`) собран серебряный набор [eval/goldset_silver.jsonl](file:///D:/Univesrity%20based/Self_Study/Programming/Antigravity/rag_lab/eval/goldset_silver.jsonl) (`sha256=377e6fe204729311...`): **164** вопроса (**134** `answerable`, **30** `unanswerable`, **57** `en`, **107** `ru`, `dev=51`, `test=113`). Все целевые пороги (`≥120`, `EN ≥35`, `unanswerable ≥15`) выполнены.
- Межвалидаторное согласие: **81.4%**, каппа Коэна κ = **0.4985** (3 класса) / **0.4598** (бинарно) — зафиксировано в [docs/validation_audit.md](file:///D:/Univesrity%20based/Self_Study/Programming/Antigravity/rag_lab/docs/validation_audit.md).
- Подготовлены очередь человека [eval/human_queue.jsonl](file:///D:/Univesrity%20based/Self_Study/Programming/Antigravity/rag_lab/eval/human_queue.jsonl) (**30** спорных записей), выборка аудита [eval/audit_sample.jsonl](file:///D:/Univesrity%20based/Self_Study/Programming/Antigravity/rag_lab/eval/audit_sample.jsonl) (**60** случайных auto-accept, `seed=42`) и скрипт расчёта точности валидации `scripts/compute_validation_precision.py`.

## 2. Проверки на ошибки
- `dev`/`test` не пересекаются (`51` vs `113` уникальных `q_id`).
- Исходные файлы `eval/goldset_draft.jsonl` и `eval/goldset_reviewed.jsonl` не изменялись.
- В `eval/goldset_silver.jsonl` отсутствуют сырые поля скрининга (`screening`, `support_check`), включены только 32 подтверждённых обоими валидаторами `yes`-альтернативы (`partial` не приняты).
- Все 30 `unanswerable` в серебряном наборе либо не имеют совпадений в корпусе (5 in-corpus), либо относятся к внешним организациям (25 out-of-corpus с `0` `yes`).

## 3. Три наиболее вероятных риска завышения/ошибки и проверка
1. *Корреляция генератора и Validator 1 (`gpt-6-luna`)*: снижена за счёт слепого независимого Validator 2 из другого семейства моделей (каппа 0.50 показывает реальную независимость, а не «поддакивание»).
2. *Согласованные правки (`revised_by="validators"`, 13 записей)*: применялись только к `question`/`short_answer`, исходные дословные цитаты не изменялись.
3. *Оценка точности auto-accept без ручного аудита*: подготовлен `eval/audit_sample.jsonl` (60 записей) и скрипт `scripts/compute_validation_precision.py` для честной оценки точности после проверки человеком.

## 4. Что остаётся человеку
- Проверить 30 спорных вопросов (`eval/human_queue.jsonl`) и 60 записей аудита (`eval/audit_sample.jsonl`) через `python -m eval.review.serve`, экспортировать `eval/goldset_reviewed.jsonl` и запустить `scripts/compute_validation_precision.py` и `scripts/rerun_on_reviewed.py`.

## 5. Расход API нарастающим итогом
- Фаза A: **\$0.0446** (`220` вызовов `gpt-6-luna`).
- Нарастающий итог по `results/cost_ledger.jsonl`: **\$0.0446 / \$5.00** (0.9%).
