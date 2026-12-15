# Отчёт инвентаризации корпуса (`rag_lab`)

- **Дата запуска:** 2026-12-15
- **Документов в манифесте:** 28
- **Успешно обработано локально:** 22
- **Ошибок скачивания:** 0
- **Документов с garbled_text_layer:** 0

## Сводная таблица

| doc_id | Статус | Страниц | Текстовый слой | Язык | has_tables | PyMuPDF (strict/raw) | pdfplumber (strict/raw) | Проблемы / Ошибка |
|---|---|---:|---|---|---|---|---|---|
| `sk_corp_gov_code_2026` | cached | 46 | digital (46/46, 100%) | ru | yes | 1 / 1 | 1 / 1 | — |
| `kase_kegc_corp_gov_code` | cached | 41 | digital (37/41, 90%) | ru | yes | 3 / 3 | 1 / 11 | — |
| `kmg_corp_secretary_reg` | failed_download | — | — | — | — | — | — | 404 в браузере |
| `qic_anticorruption_ru` | cached | 12 | digital (11/12, 92%) | ru | yes | 1 / 1 | 1 / 2 | — |
| `kase_anticorruption_ru` | cached | 15 | digital (15/15, 100%) | ru | no | 0 / 0 | 0 / 0 | — |
| `ke_anticorruption_ru` | cached | 14 | digital (14/14, 100%) | ru | yes | 1 / 1 | 2 / 4 | — |
| `samruk_energy_anticorruption_ru` | failed_download | — | — | — | — | — | — | сайт недоступен |
| `kmg_anticorruption_en` | cached | 27 | digital (27/27, 100%) | en | yes | 18 / 18 | 35 / 39 | — |
| `halyk_finance_anticorruption_ru` | cached | 10 | digital (10/10, 100%) | ru | no | 0 / 0 | 0 / 0 | — |
| `freedom_bank_anticorruption_ru` | failed_download | — | — | — | — | — | — | HTTP 404 |
| `rk_anticorruption_concept_2022_2026` | cached | 38 | digital (38/38, 100%) | en | yes | 12 / 13 | 12 / 17 | — |
| `kase_internal_audit_reg_ru` | cached | 9 | digital (9/9, 100%) | ru | no | 0 / 0 | 0 / 0 | — |
| `aitu_academic_policy_en` | cached | 24 | digital (24/24, 100%) | en | yes | 3 / 3 | 1 / 24 | — |
| `iitu_academic_policy_en` | cached | 29 | digital (28/29, 97%) | en | yes | 3 / 3 | 3 / 4 | — |
| `nu_grad_academic_policy_en` | failed_download | — | — | — | — | — | — | HTTP 404 |
| `kaznmu_academic_integrity_en` | cached | 30 | digital (30/30, 100%) | en | yes | 6 / 6 | 30 / 35 | — |
| `almau_academic_integrity_en` | excluded | — | — | — | — | — | — | excluded: internal use only (в колонтитуле: 'This document is intended for internal use by employees of EI Almaty Management University. Transfer of the document to external interested parties is carried out upon a written request with the Rector permission') |
| `zhetysu_academic_integrity_en` | cached | 18 | digital (18/18, 100%) | en | yes | 6 / 9 | 7 / 32 | — |
| `tau_academic_honesty_en` | cached | 6 | digital (6/6, 100%) | en | yes | 0 / 0 | 2 / 5 | — |
| `nnc_anticorruption_ru` | failed_download | — | — | — | — | — | — | HTTP 404; возможно повреждён текстовый слой |
| `rk_anticorruption_concept_2022_2026_ru` | manual | 43 | digital (43/43, 100%) | ru | yes | 19 / 19 | 19 / 21 | — |
| `antikor_national_report_2021_ru` | cached | — (400 абз.) | digital (docx) | ru | yes | docx: 5 / 6 | — | — |
| `antikor_national_report_2024_ru` | cached | — (561 абз.) | digital (docx) | ru | yes | docx: 1 / 2 | — | — |
| `antikor_concept_action_plan_report_2023_ru` | cached | — (191 абз.) | digital (docx) | ru | yes | docx: 3 / 4 | — | — |
| `aitu_academic_policy_ru` | cached | 28 | digital (28/28, 100%) | ru | yes | 2 / 6 | 1 / 28 | — |
| `aitu_hr_policy_ru` | cached | 15 | digital (14/15, 93%) | ru | no | 0 / 0 | 0 / 0 | — |
| `aitu_bachelor_thesis_grading_ru` | cached | 10 | digital (10/10, 100%) | ru | yes | 6 / 6 | 5 / 5 | — |
| `aitu_master_thesis_grading_ru` | cached | 10 | digital (10/10, 100%) | ru | yes | 6 / 7 | 4 / 5 | — |

## Детали по документам

### `sk_corp_gov_code_2026` — Кодекс корпоративного управления АО «Самрук-Казына»
- **URL:** https://www.sk.kz/about-fund/corporate-governance/corporate_management_code_20261024_ru.pdf
- **Статус:** cached
- **Размер:** 745.3 KB | **SHA-256:** `8f33e8a7cb263bf62021beaecdac1c48eeeff40c68f65b9f769d9ad62dcae25a`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=7 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.5%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 1 strict (1 raw) | pdfplumber: 1 strict (1 raw) | примеры страниц: [18]
- **Фрагмент извлечённого текста:** `Источник: Информационная система "ПАРАГРАФ" Документ: Постановление Правительства Республики Казахстан от 5 ноября 2012 года № 1403 «Об утверждении кодекса корпоративного управления акционерного общества «Фонд национального благосостояния «...`

### `kase_kegc_corp_gov_code` — Кодекс корпоративного управления АО «KEGOC»
- **URL:** https://KASE.KZ/files/emitters/KEGC/kegcc.pdf
- **Статус:** cached
- **Размер:** 1218.7 KB | **SHA-256:** `5a719fc05d309f6806282d1a57763de9636f0fa2a889791f77661503e1bffec1`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=1 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=94.3%, weird=0.0%, pua=20, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 3 strict (3 raw) | pdfplumber: 1 strict (11 raw) | примеры страниц: [4, 5, 39]
- **Фрагмент извлечённого текста:** `2 СОДЕРЖАНИЕ: ВВЕДЕНИЕ ............................................................................................................. 3 ГЛАВА 1. ПРИНЦИПЫ КОРПОРАТИВНОГО УПРАВЛЕНИЯ ............... 6 1. ОПРЕДЕЛЕНИЕ И ПРИНЦИПЫ ....................`

### `kmg_corp_secretary_reg` — Положение о Корпоративном секретаре АО НК «КазМунайГаз»
- **URL:** https://www.kmg.kz/upload/iblock/a6b/hvzm4uen0a72latf031hzsk02eb66x00/положение о Корпоративном секретаре АО НК КазМунайГаз new.pdf
- **Статус:** failed_download
- **Ошибка:** 404 в браузере

### `qic_anticorruption_ru` — Политика противодействия коррупции
- **URL:** https://www.qic.kz/documents/ru/komplaens/Политика противодействия коррупции.pdf
- **Статус:** cached
- **Размер:** 172.8 KB | **SHA-256:** `f2c8b9dd099984e332abe2f5da74223b603aa89b34322087b9861b6ea677b6bf`
- **Язык (эвристика):** `ru` (cyr=99%, lat=1%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.5%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 1 strict (1 raw) | pdfplumber: 1 strict (2 raw) | примеры страниц: [11]
- **Фрагмент извлечённого текста:** `Политика противодействия коррупции акционерного общества «Qazaqstan Investment Corporation» (с изменениями от 21.02.2023 г.) Глава 1. Общие положения 1. Политика противодействия коррупции акционерного общества «Qazaqstan Investment Corporat...`

### `kase_anticorruption_ru` — Антикоррупционный стандарт
- **URL:** https://kase.kz/uploads/anticorruption_standart_3795d39b65.pdf
- **Статус:** cached
- **Размер:** 266.9 KB | **SHA-256:** `d2822664ef825bc3330a3873234c13e6a1ae2968fc2df9ddbe6368ca151eac4e`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=1 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.2%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=no` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `АО "КАЗАХСТАНСКАЯ ФОНДОВАЯ БИРЖА" У т в е р ж д е н а решением Совета директоров АО "Казахстанская фондовая биржа" (протокол заседания от 28 мая 2024 года № 15) Введена в действие с 29 мая 2024 года ПОЛИТИКА по противодействию коррупции г. ...`

### `ke_anticorruption_ru` — Антикоррупционная политика
- **URL:** https://ke.kz/upload/iblock/977/hjrr0t0ngxxd9903ftxhy1ob93vjxgv8.pdf
- **Статус:** cached
- **Размер:** 351.0 KB | **SHA-256:** `8f6fc29c8a3dd8c0a712c51bf4be575f4c32f40877f9eeffcc7d39cfbcccb610`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.7%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 1 strict (1 raw) | pdfplumber: 2 strict (4 raw) | примеры страниц: [3, 14]
- **Фрагмент извлечённого текста:** `Утвержден Советом дерикторов АО «НК «Казахстан инжиниринг» от 16 мая 2025 года (протокол №06) Антикоррупционные стандарты АО «НК «Казахстан инжиниринг» 1. Общие положение 1.1 Законодательные и методические основания разработки антикоррупцио...`

### `samruk_energy_anticorruption_ru` — Политика противодействия коррупции
- **URL:** https://www.samruk-energy.kz/images/company-group/politika.pdf
- **Статус:** failed_download
- **Ошибка:** сайт недоступен

### `kmg_anticorruption_en` — KazMunayGas Group Anti-Corruption Policy
- **URL:** https://www.kmg.kz/upload/medialibrary/078/ljm2a6ifayrh7iuchbk3gvajfxy4kj8m/Anti-Corruption Policy.pdf
- **Статус:** cached
- **Размер:** 321.3 KB | **SHA-256:** `f281d62326a9e845e0bec462b3b60c0e3e8f3c32311949a91c292e0c321e4a63`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=94.8%, weird=0.1%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 18 strict (18 raw) | pdfplumber: 35 strict (39 raw) | примеры страниц: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
- **Фрагмент извлечённого текста:** `NC KazMunayGas JSC Title: KazMunayGas Group Anti-Corruption Policy Type: Policy KMG-VND-4058.2-47 p. 1 of 27 Drafted by: Sh. Nurbayeva dated ___ _______ 20__ г. Checked by: G. Moldagaliyeva dated ____ _______20__ г. Approved by the Board of...`

### `halyk_finance_anticorruption_ru` — Антикоррупционная политика
- **URL:** https://halykfinance.kz/download/files/company-documents/ac_policy2025.pdf
- **Статус:** cached
- **Размер:** 198.8 KB | **SHA-256:** `71cb0599d30d52a076a084830bb20a8931a0c6b8f59a8e779c5776adf5bfe5dc`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=96.6%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=no` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `Антикоррупционная политика 2 Настоящая Антикоррупционная политика Общества1, (далее – Политика) разработана в соответствии с Законом Республики Казахстан (далее – РК) "О противодействии коррупции" (далее – Закон о коррупции), Уголовным коде...`

### `freedom_bank_anticorruption_ru` — Антикоррупционная политика
- **URL:** https://bankffin.kz/storage/docs/1zn4ZTxo5jvKMEqFVMq8IhcHyEQtBIl2fUOBlyFS.pdf
- **Статус:** failed_download
- **Ошибка:** HTTP 404

### `rk_anticorruption_concept_2022_2026` — Anti-Corruption Policy Concept of the Republic of Kazakhstan for 2022–2026
- **URL:** https://www.gov.kz/uploads/2023/2/24/344c53f5eef91f537ebd6f6a097c8811_original.499061.pdf
- **Статус:** cached
- **Размер:** 487.4 KB | **SHA-256:** `3a29ccddad0c6c2c6fb5f572504b19c899c6788c07f63434c6c1f5d75ae741b7`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.3%, weird=0.2%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 12 strict (13 raw) | pdfplumber: 12 strict (17 raw) | примеры страниц: [3, 27, 28, 29, 30, 31, 32, 33, 34, 35]
- **Фрагмент извлечённого текста:** `APPROVED by the Decree of the President of the Republic of Kazakhstan No.802 dated 2 February 2022 Anti-Corruption Policy Concept of the Republic of Kazakhstan for 2022-2026 Nur-Sultan, 2022 2 CONTENT Section 1. Passport of the Concept ….……...`

### `kase_internal_audit_reg_ru` — Положение о Службе внутреннего аудита
- **URL:** https://kase.kz/uploads/pol_audit_b6eca7435a.pdf
- **Статус:** cached
- **Размер:** 206.3 KB | **SHA-256:** `0046198594b41cba44863e5f2b10365accfd5eed09c0db24b59a36cca3884fca`
- **Язык (эвристика):** `ru` (cyr=100%, lat=0%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=96.2%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=no` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `АО "КАЗАХСТАНСКАЯ ФОНДОВАЯ БИРЖА" У т в е р ж д е н о решением овета директоров АО "Казахстанская фондовая биржа" (от 31 августа 2023 года № 24) Введено в действие c 31 августа 2023 года ПОЛОЖЕНИЕ о Службе внутреннего аудита Разработчик: Сл...`

### `aitu_academic_policy_en` — Academic Policy of Astana IT University LLP
- **URL:** 
- **Статус:** cached
- **Размер:** 503.2 KB | **SHA-256:** `a9897f4d7192c04c83dd28c1d159f4f0fe56e6768af454bb3eab2fa82c1bff27`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=94.7%, weird=0.2%, pua=6, repl=0, ctrl=0, latin1_supp=3)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 3 strict (3 raw) | pdfplumber: 1 strict (24 raw) | примеры страниц: [1, 4, 7]
- **Фрагмент извлечённого текста:** `Astana IT University Limited Liability Partnership ДП-AITU-01 Academic Policy of Astana IT University LLP Edition 4 APPROVED by the Academic Council of «Astana IT University» LLP (Minutes No. 2 dated 3 September 2026) ACADEMIC POLICY ASTANA...`

### `iitu_academic_policy_en` — Academic Policy
- **URL:** https://iitu.edu.kz/documents/2984/Academic_Policy.pdf
- **Статус:** cached
- **Размер:** 1962.4 KB | **SHA-256:** `4c559aeaf266f856d8943552bce8b08e75fbfffa1ef6c72815f6bc089520c535`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=90.4%, weird=0.3%, pua=118, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 3 strict (3 raw) | pdfplumber: 3 strict (4 raw) | примеры страниц: [14, 15, 16]
- **Фрагмент извлечённого текста:** `Content 1. PURPOSE AND SCOPE ...................................................................................................................................... 2 2. NORMATIVE REFERENCES .....................................................`

### `nu_grad_academic_policy_en` — Academic Policies and Procedures for Graduate Programs
- **URL:** https://regulations.nu.edu.kz/bitstream/123456789/1100/1/Academic%20Policies%20and%20Procedures%20for%20Graduate%20Programs%20of%20Nazarbayev%20University.pdf
- **Статус:** failed_download
- **Ошибка:** HTTP 404

### `kaznmu_academic_integrity_en` — Code of Academic Integrity of Students
- **URL:** https://imf.kaznmu.edu.kz/wp-content/uploads/2024/03/Code-of-Academic-Integrity-of-Students-of-the-NJSC-S.D.Asfendiyarov-Kazakh-National-Medical-University.pdf
- **Статус:** cached
- **Размер:** 996.1 KB | **SHA-256:** `f1205db949adde5be33e9840e273849756af30fef536dc98078736b3d225d162`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=96.0%, weird=0.2%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 6 strict (6 raw) | pdfplumber: 30 strict (35 raw) | примеры страниц: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
- **Фрагмент извлечённого текста:** `“S.D. Asfendiyarov Kazakh National Medical University” NJSC Department of Academic Work Code of Academic Integrity Edition: 3 Page 2 of 27 Code of Academic Integrity of Students of the NJSC “S.D.Asfendiyarov Kazakh National Medical Universi...`

### `almau_academic_integrity_en` — Rules of Academic Integrity
- **URL:** https://almau.edu.kz/wp-content/uploads/2024/08/Rules-of-Academic-Integrity.pdf
- **Статус:** excluded
- **Ошибка:** excluded: internal use only (в колонтитуле: 'This document is intended for internal use by employees of EI Almaty Management University. Transfer of the document to external interested parties is carried out upon a written request with the Rector permission')

### `zhetysu_academic_integrity_en` — Academic Integrity Policy
- **URL:** https://zhetysu.edu.kz/wp-content/uploads/2022/05/academic-intergrity-policy-%d0%be%d0%bb%d0%b8%d1%82%d0%b8%d0%ba%d0%b0-%d0%b0%d0%ba%d0%b0%d0%b4%d0%b5%d0%bc-%d1%87%d0%b5%d1%81-1.pdf
- **Статус:** cached
- **Размер:** 534.1 KB | **SHA-256:** `1bc0868d58328b63588f95a4a9ee64892058435ba7a33e942e3694343405ade3`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=86.7%, weird=0.0%, pua=9, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 6 strict (9 raw) | pdfplumber: 7 strict (32 raw) | примеры страниц: [1, 2, 3, 4, 5, 14]
- **Фрагмент извлечённого текста:** `ELN "Zhetysu University named after Ilyas Zhansugurov" IRD-ZU-20-02 Edition 1 Approved Chairman of the Management Board – Rector ELN "Zhetysu University named after Ilyas Zhansugurov", d.g.s., Professor __________________ K. Baimyrzayev «__...`

### `tau_academic_honesty_en` — Code of Academic Honesty
- **URL:** https://tau-edu.kz/media/docs/Кодекс-акад-честности-АНГ.pdf
- **Статус:** cached
- **Размер:** 284.5 KB | **SHA-256:** `505447f9e8392a5d69514f72c1d8c5080c79cf843d9aa4e245fa8f722278adc7`
- **Язык (эвристика):** `en` (cyr=0%, lat=100%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.6%, weird=0.1%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 2 strict (5 raw) | примеры страниц: [2]
- **Фрагмент извлечённого текста:** `APPROVED Rector of the Institution "University" Turan-Astana " __________ G. Dzhaparova ___October 2018 CODE of academic honesty of the faculty, staff and students of the Institution "University" Turan-Astana " ASTANA - 2018 1. General Prov...`

### `nnc_anticorruption_ru` — Антикоррупционная политика (Приложение 1)
- **URL:** https://www.nnc.kz/assets/Приложение 1.pdf
- **Статус:** failed_download
- **Ошибка:** HTTP 404; возможно повреждён текстовый слой

### `rk_anticorruption_concept_2022_2026_ru` — Концепция антикоррупционной политики Республики Казахстан на 2022–2026 годы
- **URL:** https://adilet.zan.kz/rus/docs/U2200000802
- **Статус:** manual
- **Размер:** 219.3 KB | **SHA-256:** `a16ab66fb238e71bdc4d5e31dc461489c93e5906553362686e1f07e3a86e7fc0`
- **Язык (эвристика):** `ru` (cyr=99%, lat=1%, kk_spec=3 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.4%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 19 strict (19 raw) | pdfplumber: 19 strict (21 raw) | примеры страниц: [2, 28, 29, 30, 31, 32, 33, 34, 35, 36]
- **Фрагмент извлечённого текста:** `Об утверждении Концепции антикоррупционной политики Республики Казахстан на 2022 - 2026 годы и внесении изменений в некоторые указы Президента Республики Казахстан Указ Президента Республики Казахстан от 2 февраля 2022 года № 802. Подлежит ...`

### `antikor_national_report_2021_ru` — Национальный доклад о противодействии коррупции за 2021 год
- **URL:** https://www.gov.kz/uploads/2022/3/24/972d8ce1650ff0e58bb3f8298d6d16c6_original.316594.docx
- **Статус:** cached
- **Размер:** 309.2 KB | **SHA-256:** `4c110dd4acbcf623367781ac9a2d06eab1463e5bb8406dcd85290e460fabc771`
- **Язык (эвристика):** `ru` (cyr=98%, lat=2%, kk_spec=40 (0.1% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=93.7%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `Агентство Республики Казахстан по противодействию коррупции (Антикоррупционная служба) НАЦИОНАЛЬНЫЙ ДОКЛАД О ПРОТИВОДЕЙСТВИИ КОРРУПЦИИ за 2021 год город Нур-Султан 2022 год СОДЕРЖАНИЕ ВВЕДЕНИЕ Настоящий доклад подготовлен во исполнение Указ...`

### `antikor_national_report_2024_ru` — Национальный доклад о противодействии коррупции за 2024 год
- **URL:** https://www.gov.kz/uploads/2025/7/1/d5df56d3422e418b6cc416716b72db93_original.207079.DOCX
- **Статус:** cached
- **Размер:** 202.2 KB | **SHA-256:** `943b9463822625bf0d979852e80414651d21aace22fc023cc85eac91ed4f8ec3`
- **Язык (эвристика):** `ru` (cyr=98%, lat=2%, kk_spec=35 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=94.7%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `Агентство Республики Казахстан по противодействию коррупции (Антикоррупционная служба) НАЦИОНАЛЬНЫЙ ДОКЛАД О ПРОТИВОДЕЙСТВИИ КОРРУПЦИИ за 2024 год город Астана 2025 год СОДЕРЖАНИЕ ВВЕДЕНИЕ Настоящий доклад подготовлен во исполнение статьи 1...`

### `antikor_concept_action_plan_report_2023_ru` — Отчёт о реализации Плана действий Концепции антикоррупционной политики за 2023 год
- **URL:** https://www.gov.kz/uploads/2024/4/11/20caae723501d45b44cd77ea18433588_original.114802.docx
- **Статус:** cached
- **Размер:** 112.1 KB | **SHA-256:** `9d1eb7a89fba7f45baa45e3f14cc262170fbd589fa838c71bca844dbe85fe543`
- **Язык (эвристика):** `ru` (cyr=99%, lat=1%, kk_spec=8 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=94.7%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `Отчет о реализации Плана действий по реализации Концепции антикоррупционной политики Республики Казахстан на 2022-2026 годы Отчетный период 2023 год Утвержден Указом Президента Республики Казахстан от 2 февраля 2022 года № 802 Государственн...`

### `aitu_academic_policy_ru` — Академическая политика ТОО «Astana IT University»
- **URL:** 
- **Статус:** cached
- **Размер:** 625.8 KB | **SHA-256:** `c4a1d87ffaf5472a71c10dfe91979e6e38fc886c5dd0ba360f9a58ff7fd9c9e9`
- **Язык (эвристика):** `ru` (cyr=95%, lat=5%, kk_spec=2 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=94.8%, weird=0.0%, pua=6, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 2 strict (6 raw) | pdfplumber: 1 strict (28 raw) | примеры страниц: [1, 2, 27]
- **Фрагмент извлечённого текста:** `Товарищество с ограниченной ответственностью ТОО «Astana IT University» ДП-AITU-01 Академическая политика ТОО «Astana IT University» Редакция 4 УТВЕРЖДЕНО Ученым советом ТОО «Astana IT University» (протокол №2 от 3 сентября 2026 года) АКАДЕ...`

### `aitu_hr_policy_ru` — Кадровая политика ТОО «Astana IT University»
- **URL:** 
- **Статус:** cached
- **Размер:** 814.3 KB | **SHA-256:** `dd3bfeceb4077b24993a5b3697fb7802de8f64dbc1e00bebb18ae36c4a9d29e8`
- **Язык (эвристика):** `ru` (cyr=99%, lat=1%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.5%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=0)
- **Таблицы:** `has_tables=no` | PyMuPDF: 0 strict (0 raw) | pdfplumber: 0 strict (0 raw)
- **Фрагмент извлечённого текста:** `Товарищество с ограниченной ответственностью Astana IT University» ДП-AITU-36 « Кадровая политика ТОО «Astana IT University» Редакция 2 « УТВЕРЖДЕНО» УЧЕНЫМ СОВЕТОМ ТОО «ASTANA IT UNIVERSITY» Протокол №7 от «28» декабря 2023 г.. КАДРОВАЯ ПО...`

### `aitu_bachelor_thesis_grading_ru` — Инструкция по критериям оценивания дипломных работ/проектов ТОО «Astana IT University»
- **URL:** 
- **Статус:** cached
- **Размер:** 227.8 KB | **SHA-256:** `2db8b9046e55b42db4fe75d46419e42c36c74a1a22e50ee691f8994637ce83c6`
- **Язык (эвристика):** `ru` (cyr=98%, lat=2%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=93.4%, weird=0.1%, pua=0, repl=0, ctrl=0, latin1_supp=8)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 6 strict (6 raw) | pdfplumber: 5 strict (5 raw) | примеры страниц: [2, 6, 8, 9, 10]
- **Фрагмент извлечённого текста:** `УТВЕРЖДЕНЫ Учебно-методическим советом ТОО «Astana IT University» Протокол №2 от «24» октября 2025 года Инструкция по критериям оценивания дипломных работ/проектов ТОО «ASTANA IT UNIVERSITY» Астана 2025 Термины и сокращения Сокращение Расши...`

### `aitu_master_thesis_grading_ru` — Инструкция по критериям оценивания магистерских диссертаций в ТОО «Astana IT University»
- **URL:** 
- **Статус:** cached
- **Размер:** 259.4 KB | **SHA-256:** `79e42457b1ab7e490bb579e551f699225c417c7b2c76d197e59878762435fd57`
- **Язык (эвристика):** `ru` (cyr=98%, lat=2%, kk_spec=0 (0.0% of cyr))
- **Качество текста:** `garbled_text_layer=no` (alpha=95.1%, weird=0.0%, pua=0, repl=0, ctrl=0, latin1_supp=3)
- **Таблицы:** `has_tables=yes` | PyMuPDF: 6 strict (7 raw) | pdfplumber: 4 strict (5 raw) | примеры страниц: [2, 6, 7, 9, 10]
- **Фрагмент извлечённого текста:** `УТВЕРЖДЕНЫ Учебно-методическим советом ТОО «Astana IT University» Протокол №2 от «24» октября 2025 года Инструкция по критериям оценивания магистерских диссертаций В ТОО «ASTANA IT UNIVERSITY» Астана 2025 Термины и сокращения Сокращение Рас...`
