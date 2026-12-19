# Validation Audit — Серебряный набор (`eval/goldset_silver.jsonl`)

- **Дата:** 2026-12-19 08:12 UTC | **Commit:** `498067b`
- **SHA-256 серебряного набора:** `377e6fe204729311fcec230f7149202dc9547e92c42425b621c008ee54bb8467`
- **SHA-256 выборки аудита (`eval/audit_sample.jsonl`, n=60, seed=42):** `f738af6e87c2ebf021aa12d45c968ca3e96bfefa9aecdcac39959142c7070129`

## 1. Итоги двойной независимой валидации (Validator 1: `gpt-6-luna` vs Validator 2: Antigravity blind)

- **Всего кандидатов в черновике:** 220
- **Вошло в `eval/goldset_silver.jsonl` (`validation_level="auto_dual"`):** **164** (auto-accept: 151, согласованный auto-revise: 13)
  - `answerable`: **134** (цель ≥ 120 → ✅)
  - `en`: **57** (цель ≥ 35 → ✅), `ru`: **107**
  - `unanswerable`: **30** (цель ≥ 15 → ✅)
  - `split`: `dev` = **51**, `test` = **113**
  - Вопросов с подтверждённым обоими валидаторами `alt_evidence`: **23** (всего 32 из 57 `yes`-кандидатов; `partial` не принимались)
- **В очередь человека (`eval/human_queue.jsonl`):** **30**
- **Автоматически отклонено (обоими валидаторами / провал unanswerable-фильтра):** **26**

## 2. Межвалидаторное согласие (Validator 1 vs Validator 2)

- **3 класса (`accept` / `revise` / `reject`):** доля согласия = **81.4%**, каппа Коэна κ = **0.4985**
- **Бинарно (`accept` vs `revise|reject`):** доля согласия = **81.4%**, каппа Коэна κ = **0.4598**

### Матрица сопряжённости (строки = Validator 1, столбцы = Validator 2)

| V1 \ V2 | `accept` | `revise` | `reject` |
|---|---:|---:|---:|
| `accept` | 151 | 2 | 13 |
| `revise` | 24 | 13 | 0 |
| `reject` | 2 | 0 | 15 |

## 3. Распределение `eval/goldset_silver.jsonl` по типам вопросов

| question_type | count |
|---|---:|
| `cross_lingual` | 22 |
| `definition` | 8 |
| `factoid` | 58 |
| `multi_section` | 13 |
| `procedural` | 22 |
| `table_lookup` | 11 |
| `unanswerable` | 30 |

## 4. Аудит точности автоматической валидации (заполняется после проверки человеком)

После ручной проверки выборки `eval/audit_sample.jsonl` (60 записей) запустите:
```powershell
.\.venv\Scripts\python.exe scripts/compute_validation_precision.py
```
Скрипт посчитает долю `auto-accept`, с которыми согласился человек, и 95% доверительный интервал Уилсона.
