# rag_lab

Исследовательский проект для экспериментальной части магистерской диссертации:
**«Development of a Corporate AI Assistant Based on RAG for Analysis of Internal Organizational Documents»**.

Отдельный репозиторий для формирования открытого корпуса корпоративных документов (RU/EN/KK), инвентаризации и воспроизводимых экспериментов с конфигурациями RAG-пайплайна.

## Структура

- `corpus/manifest.csv` — реестр документов корпуса (версионируется в git).
- `corpus/raw/` — локальные копии скачанных файлов (игнорируется git).
- `scripts/inventory.py` — скачивание и техническая проверка документов корпуса.
- `reports/inventory_report.md` — автоматически генерируемый отчёт инвентаризации.
- `docs/experiment_log.md` — журнал экспериментов.

## Быстрый старт (Windows PowerShell)

```powershell
# Активация окружения
.\.venv\Scripts\Activate.ps1

# Установка зависимостей (если ещё не установлены)
pip install -r requirements.txt

# Запуск инвентаризации корпуса
python scripts/inventory.py

# Опционально: сравнить извлечение таблиц через Docling на одном документе (требует установленный docling)
python scripts/inventory.py --docling-sample
```
