# Отчёт автоматической сквозной проверки интерфейса (`e2e_report.md`)

**Дата:** 2026-12-20 | **Скрипт:** `scripts/m5_bC_e2e_chrome.py` | **Артефакты:** `results/m5_blockC/e2e_results.json`, `docs/e2e/*.{png,json}`  
**Среда:** установленный Google Chrome с изолированным временным профилем и флагом `--load-extension=D:\Univesrity based\Self_Study\Programming\Antigravity\Avara_Widget-thesis-rag\dist-extension`, управляемый по Chrome DevTools Protocol (CDP), при запущенных `rag_lab` (`127.0.0.1:8090`, CPU-реранкер) и `Avara_Widget-thesis-rag` backend (`127.0.0.1:8080`).

---

## 1. Результаты 7 сквозных сценариев (`7 / 7`, `100.0% [59.0%, 100.0%]`)

| # | Сценарий | Статус | Что проверено в DOM | Скриншот / DOM-выписка |
|---|---|---|---|---|
| **S1** | Настройки по умолчанию виджета AVARA (чистый профиль) | **PASS** | `.avatar-widget--no-avatar` присутствует, **`canvas_count = 0`** (3D-аватар выключен: `showAvatar=false`), кнопка голоса имеет `title="Выключить голос"` (голос включён: `audioEnabled=true`) | `docs/e2e/e2e_01_widget_defaults.{png,json}` |
| **S2** | Вопрос на русском (`hybrid`, `public`) | **PASS** | Ответ содержит «4 недели» + источник `aitu_master_thesis_grading_ru` | `docs/e2e/e2e_02_ru_question.{png,json}` |
| **S3** | Вопрос на английском (`hybrid`, `public`) | **PASS** | Ответ по GPA + источник `iitu_academic_policy_en` | `docs/e2e/e2e_03_en_question.{png,json}` |
| **S4** | RBAC DENY (`role=public` → HR-политика AITU) | **PASS** | Статус `ОТКАЗ`, **`0`** фрагментов `aitu_hr_policy_ru` в выдаче | `docs/e2e/e2e_04_rbac_public_deny.{png,json}` |
| **S5** | RBAC ALLOW (`role=hr` → HR-политика AITU) | **PASS** | Статус `ОТВЕТ`, источник `aitu_hr_policy_ru` в выдаче | `docs/e2e/e2e_05_rbac_hr_allow.{png,json}` |
| **S6** | Внекорпусный вопрос (КазНУ 2025) | **PASS** | Статус `ОТКАЗ` | `docs/e2e/e2e_06_ooc_refusal.{png,json}` |
| **S7** | «Режим защиты» — плашка `озвучка недоступна` при сбое TTS | **PASS** | В тестовой вкладке симулировано зависание `speechSynthesis.speak` (без правок боевого кода озвучки): текст ответа отрисован **немедленно**, через `5.0 с` появилась видимая плашка `озвучка недоступна (тайм-аут 5 с)` | `docs/e2e/e2e_07_defense_tts_badge.{png,json}` |

---

## 2. Что НЕ проверялось (явный список ограничений E2E без звука и человека)
1. **Субъективное качество звука и просодия речи (MOS):** в автоматическом прогоне без колонок/микрофона невозможно оценить естественность голоса Edge-TTS, ударения в казахстанских терминах (AITU, KASE, KEGOC) и громкость.
2. **Визуальная плавность анимации губ (lip-sync) и 3D-аватара:** в новом профиле по умолчанию 3D-аватар выключен (`showAvatar=false`); визуальная плавность FPS и синхронизация губ при ручном включении аватара не оценивались.
3. **Голосовой ввод с физического микрофона (STT Whisper / VAD):** проверка проводилась текстовым вводом через DOM; качество распознавания речи в шумной аудитории не тестировалось.

---

## 3. Скрипт быстрого запуска Chrome с расширением
Создан `scripts/launch_kiosk_chrome.ps1` — запускает системный Chrome с выделенным профилем `%LOCALAPPDATA%\AvaraKioskChromeProfile` и флагом `--load-extension=<dist-extension>`, избавляя от ручного подключения в `chrome://extensions/`.
