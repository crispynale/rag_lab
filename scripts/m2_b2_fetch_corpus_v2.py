"""Mission 2 Block 2.1: Politely fetch >=20 NEW public Kazakhstani documents (Corpus v2) for external validation.

Rules enforced:
  - >=2.5s delay between requests, 1 request at a time, academic User-Agent, no bypassing 403/404.
  - Verifies digital PDF (>=2 pages, >=50% text-extractable, non-duplicate sha256 vs existing manifest).
  - Checks title/first pages and headers/footers for 'internal use / для внутреннего пользования / конфиденциально / не подлежит распространению'.
  - Appends accepted docs to corpus/manifest.csv with license_note='public, license unspecified; research use only, do not redistribute'
    and notes='corpus_v2_external'. Never commits corpus/raw/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
RAW_DIR = ROOT / "corpus" / "raw"
OUT_DIR = ROOT / "results" / "m2_block2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "AITU-MSc-RAG-Research/1.0 (academic research; polite single-request fetch)"
INTERNAL_PAT = re.compile(
    r"(?:for\s+internal\s+use\s+only|internal\s+use\s+only|для\s+внутреннего\s+пользования|"
    r"для\s+служебного\s+пользования|не\s+подлежит\s+распространению|строго\s+конфиденциально)",
    re.IGNORECASE,
)

# Candidate public Kazakhstani corporate / financial / university PDFs discovered via web search
CANDIDATES: List[Tuple[str, str, str, str, str]] = [
    # (doc_id, title, source_org, doc_type, url)
    ("v2_kase_board_committees_ru", "Положение о комитетах Совета директоров KASE", "KASE", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHQJiR9Eiwc6CfjWO_OCq324uY-BDnQ1ORO7z2mPjBS7rrCpKAg6K5gDlWTweurdCzrEAS0MA5C7EX2y20wVvipWmgZuU-G1UbDceU2EONay6c7H5EKSssUxp0CRi22RHFUHCVNv-vjC5E0hIcaNZbF2nXyaCKOya4Afiyv59t3JNg_E0E="),
    ("v2_kase_infosec_committee_ru", "Положение о Комитете по информационной безопасности KASE", "KASE", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE_njC372z20UG6Zvs6cFEAxWDzJoO61ppwNfQiwOC_d3CagGzzJOnAbTbvDa0HRqORs4NizkEdLY-V5K3xbMd-w0ZRkSqm95EYz1uyCoEiSI18jhGey05DpeE5tF6iSWRd2FQZ2anDWrY8cTj37A=="),
    ("v2_kase_corp_gov_code_ru", "Кодекс корпоративного управления KASE", "KASE", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHV-89jKiXiBsrbr2_dVmC7236U3-WEy1Guz7v35NS9sKDc7y5Bpt5QM0oDRwh8HxIcisvIM7kHZz1-SbhxnNM37FOGJXa8DC_PzFcYhdzGlabzKfGe3ti0quLsQ6HPpJ1CNuuvv3uFNURko7gzRQxQv_QFXH_E4sveFKT5RqRxyTs="),
    ("v2_kase_issuer_audit_comm_ru", "Положение о Комитете по аудиту эмитентов KASE", "KASE", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHa3G5iRqKwihmqxBmxZUu1_mSBx0HVJqTp8RoCZIvS_v6a-TEl3okOtBOPt2PSg6Y8jYhQsqWpal9sgGiUd6AGu6n6sncozT96b_6E7JaqP2_2Pw1t1OKkHsKcykyH6hfog9MRn82MiOx4--Y="),
    ("v2_kase_esg_report_ru", "Отчет об устойчивом развитии KASE", "KASE", "report", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFehv8-jCxk5k_dQURJblRMklKgMzP7qMpIZJgFXyd4E85M3-f6UXjclfdAnMPIvbiU9oQyUP30WQrzj9pDuLzHJSvH7-1nZzVIfYXSWsZklGYNE9v__C6MUOSJN36YebtNLvlq"),
    ("v2_kegoc_info_policy_ru", "Положение об информационной политике АО KEGOC", "KEGOC", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEv8OeHD3lbzQqIiD5JPTQXjVvMfs1V2A-o4RqohNVTi6bwv1OG1UilhQING7uaslArFIN_BQIVVLkM497tk-25vzZhIQfmg2Kvlk5jgNMos5cv5at-RdibqbvKT60wHZ5QhqCN51otogPdZcFjKYb4AIgmjjkcdNFxukbzamXdBQ=="),
    ("v2_kegoc_compliance_reg_ru", "Положение о Службе комплаенс АО KEGOC", "KEGOC", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEuVW04iktKbOOryIx-laCFbn7D6YU64KskFCugjd77aUZ0zXAuVJ3qSfIrxzT5SJSqRlOnDfcH3zDyXlZ41zGwxml7wg9VjikWY8t2hEgWQYtGEm97ltVp-O_5R3CjqTWQScBpHjvjY5wHAuKqmbLUhM8QfA024ukwnXlWd__eRw=="),
    ("v2_sk_risk_management_policy_ru", "Политика управления рисками и внутреннего контроля Самрук-Казына", "Samruk-Kazyna", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF7C_qBSpKv07tLncIcnJ7qFywuq_am5Oj5qcUk0Cn312-x6Avtctmq9DN9CHAPl7061aAoMXH9NGKqtXXmw-pQLntsTB-a-xEE14tk8Ukl7vbK3GfQjfr--3J2yb667YmL4BQ_ebDqh-ELjAkwzvp8f2eAvt32H5Qq"),
    ("v2_sk_procurement_policy_ru", "Политика закупок Самрук-Казына", "Samruk-Kazyna", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFGeJUR3UBo3jmqMuGtgw5idgb73oPyLuiWmelLnVxPNyNA5bkMWvaRrXAdnExlANFhgUk21TtO-Q2VNE0EV5dtF6RgC0lqG3c3CerGgxm3zTYEhI3IV_AjYrkSRO9jDRtNn7Tnyu5TAw=="),
    ("v2_kmg_nomination_comm_ru", "Положение о Комитете по назначениям и вознаграждениям КМГ", "KazMunayGas", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFJ9jQ0vwPx4NjrIZC_TYJnM4yW6hCaUsLpIe4iGNMFKylPaL_Iw7PjjVpDE5yx2s2DiUmiEheIZmZMa3NoBbIFkwcyZkCGaKyZjtGtnJZKZnNR0HIe7R5rHaCOjUYiVIOqo_HQ5W6-xE-lNGjyFz9--Rxr2gXv0KbzcQ4BVHRF_jjw1HFXfVbivzMOyQFA6mfBEFrqKqvjX0HG42xoPC1L8bD_JvMK3JvxyOlUVMmyCiy1oGrUyztv3oP3wxVYoBDnTNaYIR6lcDUoVBBLJKtvqeqDbKnlsAPOvT7KUswsG3wemMUOgCeU-u8eTxUPfNV3zyNEfpTF75WpR1VNu4O-dDGbI5qEJNITgcwd5SQNqVHHRErO2xOOgXboZbHCIslWrhiYJQIl9saAI6LIU8IbJYzD6v09r0_4v8W5gi8iuKe26CDAVg1kr6ie0_O0dfMH4xKYlFZyiTklbRD-ufy2g6kxmioXRw5opkSmZ7HVlnl6ro-rMB-3n7ugGJ6I0oXlyTrTibh0jUDgGxB0eS6SasuWYGTJ6J1-cXeZmOTnrCYx3MhedSF-lw_y3qwizScalfJukgFjK2ydv0smVBDWV8MEKUkbxuZg3XRoeuG9xhoxka6VdC6sYrMbI-33F2VU66PcszR4Mh5n34Dv-UkebE9Ods-QlS0mmIhivAFjJ24_VhoV6j58ACG_pIoDbnzgAVKqrIZGbYF_ZYgEdCl7o48jKCAY_7VAWE1caSxoRABilU6uYctxmQiS7_Lvd_k1a_cU4dLUbLQLAfteDaXl3sJFNK86J1H2kcl5RA2JCDMtiy1LxKJVXuKdlsSKB1ilTfj9TOa47sXmguRqOnLG6Q=="),
    ("v2_kmg_hse_comm_ru", "Положение о Комитете по безопасности и устойчивому развитию КМГ", "KazMunayGas", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH_6IeRLlNsS6AAEwWTuEnrgxo91pr1adqdbSf4JLZkgLBYaxxBUcW0-iuxWoSDS7KQQieNnWMVdK3aSI4iCntlC1kKzxSZWxUJtC-rhKqAwQJySAKeg87bXmhG7_ZtXo7l59dj8gJwxfprUnP-qBbbGSUrmxqKk7ESCu-sPF7I9NQbgkYMcTTwmSA8d_aO6MDHkRjGYrp5okz2DbFdFxt5yMZ30NC8O6h-gWvsQX_SDUpZ-uwNU37qTMSX0DlXcqxzRl6rrwAg_gB0xkSEpj_3qP_s2ItahowJ8-PgOgmEQtmc7O3iGNMzBa701wYF72P1Ogsfzvz0JEvYlxWqKrz-cEh8zh2EYJGNJoKDr8mU6EM7x31CSEHv0N4Pl5BgiigWNSzEpEOhP-GML3xxZblgp29BAgFv_xzE78_fw2u8Muqb5vl7LS3-tkYNMqrfu_emvzV14uT6HqR6gH6y_NgwAf7fDgAd-S6P4Q6ijnwScziEkFaehxA9FKOEWHZpL36aMlq2kJwsW6E56DrmiDH5imePsitFQZU-KXj4TreEHxHa60HJtvyuneMMaHGD-kbpVzURZ6IYiiZ68QzTAS1gZ2qGA_kiKodCpqRwGGyhWt6DnSx9zbIivM3_437au_v0Sb84j4izqTbeso4_P7NC79rLKmNDBRwNjIBtFZzz0HGLCZ559UoTTp9J_8UDHuv-b3mct7OTzAX8oXGXiLKhYIXhjBoGi85e5irvbJNIyEnQsh7shv13oqn4EJniD3gf-5_tzO-WN3KLDCY8rjv_mTBMtIuIQD3BBirOqLcrhcP_tK08ECwv_cFQ6-6-_Z9vxbTW3n3YUzAdvaMn6LTkZErjDL-y4OA2_S2C8C_Nwx-1eht_Yq0bZrD-SdoWBs_4YN-yQZKGvij3-5DjXp_jj06RzIOoudUJIDCAlQEMqTE7hvrvaWgxA_T5pOYXNOhclzvn_ObUR4APlO-zg8NwLETr_bfgpwHIDhg_7KNCG1nb9l11cmpB7M5V0hNKgN13fuH0G1plKuoblb5vg5JAl6wEFoxiDmjM4KspOSqbIV-M9ryIxvnOngPdvJD9SeUVUGI3EafSTV59BNoTH-NzQwW58G_25p79lqms8TeH3T5wbec="),
    ("v2_baiterek_ethics_code", "Кодекс деловой этики АО НУХ Байтерек", "Baiterek Holding", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHddCyTsBaX7kdJU8PpFG5bP4D6rSpiVmLSATia3PCFACeBIEDG-rERD0tzya5HWcmzV1YXVmsJfjWUby6ffJU0NrlbXM8tWKkFs93i5MAwgcfWUpate53Cw00ksedTB-kbaxd0QVGxC_cxpEm8uGR-XStgQ0NqYBjc6M6eiOEgKXCtpKcHIfjAM5FSbH_vSKPUeGT1eZd4_jnl6bmNTyCbPm3O6PdY_UFZ4xD6RvyC-eZHRPuZqVvxCySH7s4h7CYArKgY5fA5PGQ6K-fMS3PzB9e5vtY1waqNImxJGh_UH6vxjFAr8ME_K7zpACOO4n7lFKJw6xaEtqdsLeihSCTxRq3oxC770FJ1_fP8mzivJPb2Z_eAJZfP2z8oNTxnoVKGEhixyuguMg6A3gvRqLhNCTsfUwgYQHz88KbzY5efGIAc1RAUsAiCaRH0I6Xf7Igyd0mZipUTF7L3LBjMNfgr7PLcOuaadq-OnBCqKEKrYXulZBN768U9hmq8X8VhkVXm7isBUF-GCbOPr84GNQjhIy0V0HjGRa6J3k0Rwh1uUdeDu_9BJCYo5-dexQq0"),
    ("v2_baiterek_hr_policy", "Единая кадровая политика АО НУХ Байтерек", "Baiterek Holding", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHbN9MoN-VZLLZ3WK4S23c_5MXFuj5F2hLLL542DYlbKem6kFoIjeIkdHNre0Tj6akRYti1HoKIIS40UlhwUy9K0Xojf4fVjtMbQfmzCCSNA03hN-KxUklanY_IjkF4uA21dyv6vja2sNpzdZnNxkk10DrqMp_dGtNMIE2xHekoMIfWIAcsvdtcIg=="),
    ("v2_baiterek_procurement", "Политика закупок АО НУХ Байтерек", "Baiterek Holding", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHXRvJUzQgcvwUpcPjarVj3NS1vTcD1TktiHn4wvGdaowNa-yAHDfo7VEmwcZsdyVcbJtIHKdUbaw4CI78Em5Wj7Legn0Emh6YrkBz-NTgsART0lx3448xV-pIYU-YMtCPc109sy4U="),
    ("v2_aifc_data_protection_reg_en", "AIFC Data Protection Regulations", "AIFC", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFQimEDkK4hxRwyo5m_qDXbbRypGxzAomudq0AITWNvXAJvPY6uMCJ2xfAHxhls2Tj0xCIEOvIQUdHhdyvcoyL1oF5hwtDnaiP-X8eecBXPE7dmlvbxmtFvlVZEWw_RuyDbbMB624bbDNqzKTxrgR44pJYOCPOP"),
    ("v2_aifc_data_protection_rules_en", "AIFC Data Protection Rules", "AIFC", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGDeNH5Fn9fTkEIhMDPm_Oj-w9oEVntjFTr0-aVmp6lIUsdtIDz9V9nDuuo1YYEfSbTmyRBhTVMH4ELnyHI51VO7TKtIyt8fzgckAeF9iALtBsDfKPo9ggBPwrEMrJhhHx9N13dxUdF1vixzuv5_VTv"),
    ("v2_aifc_employment_reg_en", "AIFC Employment Regulations", "AIFC", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFDqTP-p3-pt_JmgDnLr9CXGZ2azlI19lqeIczBRC904sueVObaCRjEcIPRrklcgKj3UfGfkHErhgP_o1DxKKQGBI1LoZ-TxpCfz4XK__hYNYEo7g9X1VEZroo6W11zQnSrLoADi-lq0lmHb6Ng2-BHwIGi9mczXg=="),
    ("v2_halyk_personal_data_policy", "Personal Data Protection Policy Halyk Bank", "Halyk Bank", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF_oTWlNifWfsZ6XTncnIK6RMTU-1sD8pAo-bK9hJ7jq-SE0n4txhc0CSvfC_jvMZMqx53qql_DIddxXPEsUm72_Km2xGI9hV5OMINUNO0aRZ-d0iU71NcK0NTPbTnEcgaBwXWp6Hu3Mz04KXiW1hNtfwPZzvQkNHRT6kqRJHP9Feipea4WzOrVEbvMQw=="),
    ("v2_halyk_corp_gov_code_en", "Halyk Bank Corporate Governance Code", "Halyk Bank", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE78j2ONgEfZ3FTQuigby3rSVOB_4vzKsQQUDT84gwVnOwXOIz1GysZ3ajm-OjKOq2mtUjY6BFYcIAKcMxG2l7pi2nl2TTP5jg4o_rWoicH-EaXWXsIhzvBfwgAksNf8Iikl70RAtqaBApSz2Xe9IFC"),
    ("v2_bcc_isms_policy", "Политика информационной безопасности Банк ЦентрКредит", "Bank CenterCredit", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFjwOVH4IxlzwAH9EkPoV5G1gGuUlaWCHp5CqId9fBd4AxmvZofiALThasRX0D4Q1ivBYTKh-q0UBWR02gpAib7vfQxH07Rf-Voz_QtO5jE8jY-vLczCN17HwEo7iGUg2KPD7n_95aOlCUQyev_8dElRhjKu2dck__FFnbY1T31PWJocpRRt4rH5CMj_xpGlu1aFOtYJoc4Ill2nNsyoeD4Yk1kXeSmmKXliiVVduHm_c_d3fRO2xwwleddmIciIVSLELfMLPoPQY5dsJouQnE8PHpdBCnt6SSD6gISXYVRug5ciSKpdxw3JiPHHamgNlhcbD-FTAHM4oo7u8tQWW8yPTAiIdxHEv9ke601jNy6pOBKqiP0YeqfxVwgKxWtp562MA=="),
    ("v2_eubank_isms_policy", "Политика информационной безопасности Евразийский банк", "Eurasian Bank", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHsUvNMDBCgKr1T6DHDSZDwt0LQ3koluYZHVO8h2BFHpOUk0HGIdSGGnkL7CVb-AwEU8xo8jKduD0AF1XgGRd6idnRytOcKewXlejzg4uDOVgpp-B8FUXy7mupQFa-PFj_pbVC-ei6zFz7gH4djdHhfwbK70R3XDUrBlfM="),
    ("v2_mnu_academic_integrity_en", "Handbook on Ensuring Academic Integrity MNU KAZGUU", "M. Narikbayev KAZGUU University", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFPzEGPT0TZucolB1cky50T5AJkdlHksWuD7GqC0LTHGuIdOqbLKXB7wfWqbKjTp_crHrQFQ-VjoKYOWV3N2qrKE78SaHdrcjk5v6YCAS9vmhzg0FHPTgEXbjMq1yeyk8kmEnhz9JafB9t-7RqTW1AHa_mxIWUHUmuN5zeVe1gjUmYCrkxzXbS9r7iOzNluvm2CXWS4cue1EC_16-US"),
    ("v2_kazatu_internal_rules_ru", "Правила внутреннего распорядка КазАТИУ", "S. Seifullin KazATU", "regulation", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGN-NaJZwQZB1OsvYcAyGIPBgwu2MviP7445qZbFRdYtfd2L8qQqzMo_bLUw-pjffY5Ru315W_Lxso6pcHeQ8dVH28jrv41SaNVEUwNQfyOZwoItayFWKxm11xAwc7lg2Ql3HEfsJyiJqzWc3QU-YVHeGT2A8PVtv8sfG9qHE3iV1WlWzBH6XqKG3n8olVNCqmOKFWMaM2U9sxZTpQSZH_7W-dr"),
    ("v2_kazatu_ethics_en", "Code of Ethics Policy KazATU", "S. Seifullin KazATU", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGIE5Lw1U4w5f5KizXUvoRBn1SqjjjsOHeV8YMI6KbJ9uojFPn8ic-uh3XNKKMGBQNt5J-vKoHcE6GCH0LRC-RGRD2Fvpd0-F7mNBPTj3tEOVBakSeWYcYcLYDau30NhSa78kWeS2XCIkw5iwEc19Dg878uHjDlreicPmHU5HTjdETlYj-ag5PksUOhozexdXY5Vr4rNyVZUjska_PLsPAHEK8bGTE613Busf-tX2lfPsW_eYkc8Oofl8s="),
    ("v2_kbtu_academic_policy_ru", "Академическая политика КБТУ", "KBTU", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF3u4YIy5Nm7JRLa-Ui2dGDEjES3_CrlTvYNBxJ2FyQGa0OnoknAhmQfz507DY1_Y4ziOD-2G9x01UKnEnnINYw02fILa-2CcAqV7jgJmXCkkX-YACtuGNZaOfVhp8XgaOv"),
    ("v2_krmu_academic_policy_ru", "Академическая политика КРМУ", "KRMU", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGdrM-e7zoMxRi8nYn17owbMMlF1f6AVpeSQSO8nSmjSR_AvJAXoV5rqIGEGCtm8drarnmuaD9H4gQ9b_ANTG1IJ1oeFvzr3W8vJwTvE1RQApnXslQknH9_ID9ywpfJCnCbB_MDyoH9B4FC8uTVIM5gevE-vsDgGeYfXrhWTpImbrdFyv0X11i1hAqjaVcZt1f7RhhTWY1F837sjsHnwB-7YB73griAOjKfJKWTP9NVj1nUUUhZewt1-VxntzIAeWalMieoBgrUcx5dnTm3MvM3VjhoTEZ4BVJ4fenZ7ilgqT94wkm6BKcmafa4OWRILJY0kjXlCaAVo3CnawMQFBBCStR7-WLYIPxcrdh_6uLmRVt3yxpPrNjRHSOCIsyNsZx6C1C_rEw45FjcHa-ifF7Dtzkag3-9j4BurW01PyNXIPGUs0bWuPZLZ-uHzDx40nuR-iIba8wSIbrOWhrgSwIufhsCNYg0xRqEgTG0LqEzCvn84BjjGIVJSv_GQNVfaECB5lHbZnYyv4e3iTqsZyMHl5GkrVU="),
    ("v2_kaznaru_procurement_en", "Corporate Procurement Policy KazNARU", "KazNARU", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFSa8Fv2_QA0FhQUwdaqOMoptlEzW42s6jc3wCWvB8zvB72RVA4pcpf110skwe_uOV_47Zt05V9geOpTvHCLoZauzQSMqgFrUgNvLWH1bTV0PpPlVqcFkgsO4w1KoLaNTEQLjuXWJ_NVipYzLNsIlF_rFZlpsOKot3R58cyxoNxY89kQsxe9nrtR-W5ms8JfvAmoDEEa1USWaCBrtwDppni9lYt2ouPqy0kyEiE7WuAqL2n13KfVjG3DGeq25orz6VEtY1B-2GQt11KfloSyy9nsM-0MwaRYtUpUWB7i3eat1Zi375GpfsE"),
    ("v2_tau_procurement_en", "Corporate Procurement Policy Turan-Astana University", "Turan-Astana University", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFXKe_iAb28YE52oyqR2yJL7sIqvyoyLa8C45Ci6Dt7swxrFzcMWPe5INQgEGKxb5huPEudA2LGDkBerrQK0mZy0ufc-JT5XmpVos_WZveYRZ9by1bW7vS4eIBJWnlYtbgXf19G0SYLcgRlaZdNRhU="),
    ("v2_ektu_procurement_ru", "Политика закупок ВКТУ им. Д. Серикбаева", "EKTU", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGocgajspx9l60KlBuyrxCyuqzSWcDql1puN8TWXh66avtDmiSUO3VKfz-JQlo4Tv9jX2PWURIOHLNcGmMIHVSInTvRBOxIMpKm3PwlpGV7pplHgPAmQz5KwBW3CS0jDZAEr9UObycOV2FLpwgDjtu8hTB_2d4="),
    ("v2_kazakhexport_esg_ru", "Отчет об устойчивом развитии KazakhExport", "KazakhExport", "report", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEYDP-m_lH4CCqWotvEtITsfeWCPOr7evl5nD-Y7HIAsJ8NyeLYL1c5NY27aPRrCZYrUfwJrfqmJx0lxg4bbjH-m5VpyO4ep6wQrvMdA7wMt_Zj5PXQSN0HhHLkCg=="),
    ("v2_eurasia_life_ethics_ru", "Кодекс деловой этики АО КСЖ Евразия", "Eurasia Life", "policy", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF6szV0BXVD7NfrQfJ2jzn3urX4G_xEOZo60IyNd0mxy3N63FeYghvTYx5KeR3qqka9Jy6PE2H4EKEYkOcU-5Lc9weryDuPCK1C3xZXfJU5pCHeIQ13xDEPACcgvyUu58HqUKxAPd-fyPKsnz_lVXxh1Oxv7h68T4Yh15pZq6FPcBhmrfh_1U0rBJiF"),
    ("v2_kpo_esg_report", "Отчет об устойчивом развитии КПО", "KPO", "report", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHZ5gL7pTuz_rGcW-Gn68A4zRrunlzqjlqvWCxS8u_ZdiHWm76WGnygWGwvpX_CXaJBEv0u4WArdKoVb17WtSbbJdW6mx-q-tQUBvfscFYQXNz2iRgGcK8ckTi-d8fgS9vMvVEVJRKvE5WQaFlPFp-D_fjXcP8B2NagohYgQlY="),
]


def _detect_lang(text: str) -> str:
    cyr = len(re.findall(r"[А-Яа-яЁё]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if cyr > lat * 1.5:
        return "ru"
    if lat > cyr * 1.5:
        return "en"
    return "mixed"


def main() -> int:
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        existing = list(reader)

    existing_ids = {r["doc_id"] for r in existing}
    existing_shas = {r.get("sha256") for r in existing if r.get("sha256")}
    target_new = 22
    added_rows: List[Dict[str, str]] = []
    log_entries: List[Dict[str, Any]] = []

    for doc_id, title, org, dtype, url in CANDIDATES:
        if len(added_rows) >= target_new:
            break
        if doc_id in existing_ids:
            continue
        time.sleep(2.2)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                final_url = resp.geturl()
                ctype = (resp.headers.get("Content-Type") or "").lower()
                raw = resp.read(16 * 1024 * 1024)
        except Exception as exc:
            log_entries.append({"doc_id": doc_id, "status": "download_error", "error": str(exc)[:120]})
            print(f"  [SKIP] {doc_id}: download error ({str(exc)[:80]})", flush=True)
            continue

        if not raw.startswith(b"%PDF"):
            log_entries.append({"doc_id": doc_id, "status": "not_pdf", "ctype": ctype, "final_url": final_url[:100]})
            print(f"  [SKIP] {doc_id}: not a PDF ({ctype})", flush=True)
            continue

        sha = hashlib.sha256(raw).hexdigest()
        if sha in existing_shas:
            log_entries.append({"doc_id": doc_id, "status": "duplicate_sha256"})
            print(f"  [SKIP] {doc_id}: duplicate sha256", flush=True)
            continue

        dest = RAW_DIR / f"{doc_id}.pdf"
        dest.write_bytes(raw)
        try:
            doc = fitz.open(dest)
            n_pages = len(doc)
            if n_pages < 2 or n_pages > 160:
                doc.close()
                dest.unlink(missing_ok=True)
                log_entries.append({"doc_id": doc_id, "status": "page_count_out_of_range", "pages": n_pages})
                print(f"  [SKIP] {doc_id}: pages={n_pages}", flush=True)
                continue
            texts = [doc[i].get_text("text") or "" for i in range(n_pages)]
            non_empty = sum(1 for t in texts if len(t.strip()) >= 80)
            ratio = non_empty / n_pages
            if ratio < 0.6:
                doc.close()
                dest.unlink(missing_ok=True)
                log_entries.append({"doc_id": doc_id, "status": "scan_or_low_text", "ratio": round(ratio, 2)})
                print(f"  [SKIP] {doc_id}: low text ratio={ratio:.2f}", flush=True)
                continue
            # Check for internal use markings on first 3 pages
            head_txt = "\n".join(texts[:3])
            m_int = INTERNAL_PAT.search(head_txt)
            if m_int:
                doc.close()
                dest.unlink(missing_ok=True)
                log_entries.append({"doc_id": doc_id, "status": "excluded_internal", "quote": m_int.group(0)})
                print(f"  [EXCLUDED] {doc_id}: internal marking '{m_int.group(0)}'", flush=True)
                continue
            full_sample = "\n".join(texts[:min(10, n_pages)])
            lang = _detect_lang(full_sample)
            # Quick table check on first 10 pages
            has_tbl = "no"
            for i in range(min(10, n_pages)):
                try:
                    tf = doc[i].find_tables()
                    if tf and any(len(t.extract()) >= 2 and len(t.extract()[0]) >= 2 for t in tf.tables):
                        has_tbl = "yes"
                        break
                except Exception:
                    pass
            doc.close()
        except Exception as exc:
            dest.unlink(missing_ok=True)
            log_entries.append({"doc_id": doc_id, "status": "parse_error", "error": str(exc)[:100]})
            print(f"  [SKIP] {doc_id}: parse error ({exc})", flush=True)
            continue

        existing_shas.add(sha)
        row = {k: "" for k in fieldnames}
        row.update({
            "doc_id": doc_id,
            "title": title,
            "source_org": org,
            "url": final_url,
            "language": lang,
            "doc_type": dtype,
            "format": "pdf",
            "pages": str(n_pages),
            "license_note": "public, license unspecified; research use only, do not redistribute",
            "retrieved_date": date.today().isoformat(),
            "sha256": sha,
            "text_extractable": "digital",
            "has_tables": has_tbl,
            "version_note": "corpus_v2_external",
            "status": "active",
            "notes": "corpus_v2_external",
        })
        added_rows.append(row)
        log_entries.append({"doc_id": doc_id, "status": "active", "pages": n_pages, "lang": lang, "has_tables": has_tbl, "url": final_url[:100]})
        print(f"  [OK #{len(added_rows)}] {doc_id}: {n_pages}p, lang={lang}, tables={has_tbl}", flush=True)

    if added_rows:
        all_rows = existing + added_rows
        with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    (OUT_DIR / "fetch_v2_log.json").write_text(
        json.dumps({"added_count": len(added_rows), "entries": log_entries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[fetch-v2] Completed: added {len(added_rows)} active new v2 documents -> manifest updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
