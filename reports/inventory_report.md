# Отчёт инвентаризации корпуса (`rag_lab`)

- **Дата запуска:** 2026-12-14
- **Документов в манифесте:** 3
- **Успешно обработано локально:** 2
- **Ошибок скачивания:** 1

## Сводная таблица

| doc_id | Статус | Страниц | Текстовый слой | Язык | Таблицы (PyMuPDF / pdfplumber) | Размер (KB) | Ошибка |
|---|---|---:|---|---|---|---:|---|
| `sk_corp_gov_code_2026` | downloaded (HTTP 200) | 46 | digital (46/46, 100%) | ru | yes (1 / 1) | 745.3 | — |
| `kase_kegc_corp_gov_code` | downloaded (HTTP 200) | 41 | digital (37/41, 90%) | ru | yes (3 / 11) | 1218.7 | — |
| `kmg_corp_secretary_reg` | error | — | — | — | — | — | Network/request error: HTTPSConnectionPool(host='www.kmg.kz', port=443): Read timed out. (read timeout=30) |

## Детали по документам

### `sk_corp_gov_code_2026` — Кодекс корпоративного управления АО «Самрук-Казына»
- **URL:** https://www.sk.kz/about-fund/corporate-governance/corporate_management_code_20261024_ru.pdf
- **Статус:** downloaded (HTTP 200)
- **SHA-256:** `8f33e8a7cb263bf62021beaecdac1c48eeeff40c68f65b9f769d9ad62dcae25a`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=7 (0.0% of cyr))
- **Таблицы:** `yes` (PyMuPDF: 1, pdfplumber: 1, примеры страниц: [18])
- **Фрагмент извлечённого текста:** `Источник: Информационная система "ПАРАГРАФ" Документ: Постановление Правительства Республики Казахстан от 5 ноября 2012 года № 1403 «Об утверждении кодекса корпоративного управления акционерного общества «Фонд национального благосостояния «...`

### `kase_kegc_corp_gov_code` — Кодекс корпоративного управления (KEGC)
- **URL:** https://KASE.KZ/files/emitters/KEGC/kegcc.pdf
- **Статус:** downloaded (HTTP 200)
- **SHA-256:** `5a719fc05d309f6806282d1a57763de9636f0fa2a889791f77661503e1bffec1`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=1 (0.0% of cyr))
- **Таблицы:** `yes` (PyMuPDF: 3, pdfplumber: 11, примеры страниц: [4, 5, 7, 9, 12, 17, 24, 31, 38, 39])
- **Предупреждение по кодировке:** private_use_glyphs=20
- **Фрагмент извлечённого текста:** `2 СОДЕРЖАНИЕ: ВВЕДЕНИЕ ............................................................................................................. 3 ГЛАВА 1. ПРИНЦИПЫ КОРПОРАТИВНОГО УПРАВЛЕНИЯ ............... 6 1. ОПРЕДЕЛЕНИЕ И ПРИНЦИПЫ ....................`

### `kmg_corp_secretary_reg` — Положение о Корпоративном секретаре АО НК «КазМунайГаз»
- **URL:** https://www.kmg.kz/upload/iblock/a6b/hvzm4uen0a72latf031hzsk02eb66x00/положение о Корпоративном секретаре АО НК КазМунайГаз new.pdf
- **Статус:** error
- **Ошибка:** Network/request error: HTTPSConnectionPool(host='www.kmg.kz', port=443): Read timed out. (read timeout=30)
