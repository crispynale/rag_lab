"""Data-driven query enhancement for Block 3: translit recovery, domain acronym expansion, and optional bilingual rewrite."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Reverse Latin -> Cyrillic transliteration (longest digraphs first)
DIGRAPHS: List[Tuple[str, str]] = [
    ("shch", "щ"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("ch", "ч"),
    ("sh", "ш"), ("yu", "ю"), ("ya", "я"), ("yo", "ё"), ("ye", "е"),
]
SINGLE_LAT = {
    "a": "а", "b": "б", "v": "в", "g": "г", "d": "д", "e": "е", "z": "з",
    "i": "и", "y": "ы", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о",
    "p": "п", "r": "р", "s": "с", "t": "т", "u": "у", "f": "ф", "h": "х",
    "c": "ц", "j": "й",
}

RU_TRANSLIT_HINTS = {
    "kak", "kakoy", "kakaya", "kakie", "kakov", "kakova", "skolko", "kogda", "komu",
    "kto", "chto", "gde", "dlya", "pri", "ili", "soglasno", "politike", "polozhenii",
    "pravilam", "kodeksu", "otchete", "universiteta", "korruptsii", "studentu", "rabotniku",
    "srok", "poryadok", "trebovaniya", "komitet", "soveta", "direktorov", "audita",
}

DOMAIN_ACRONYMS: Dict[str, str] = {
    "AITU": "Astana IT University",
    "IITU": "International Information Technology University",
    "KMG": "KazMunayGas КазМунайГаз",
    "КМГ": "КазМунайГаз KazMunayGas",
    "KASE": "Kazakhstan Stock Exchange Казахстанская фондовая биржа",
    "KEGOC": "KEGOC",
    "QIC": "Qazaqstan Investment Corporation",
    "СВА": "Служба внутреннего аудита",
    "АК": "Аттестационная комиссия",
    "ВНД": "внутренние нормативные документы",
    "АПК": "Агентство по противодействию коррупции",
    "ППС": "профессорско-преподавательский состав",
    "СД": "Совет директоров",
    "НПА": "нормативные правовые акты",
    "СУИБ": "система управления информационной безопасностью",
    "ISMS": "Information Security Management System",
    "PEP": "Politically Exposed Person",
}


def looks_like_ru_translit(query: str) -> bool:
    """Detect Russian text written in Latin characters (translit)."""
    if re.search(r"[А-Яа-яЁё]", query):
        return False
    words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", query)]
    if len(words) < 3:
        return False
    hits = sum(1 for w in words if w in RU_TRANSLIT_HINTS or any(dg in w for dg in ("shch", "zh", "kh", "ts", "ya", "yu")))
    return hits >= 2


def translit_to_cyrillic(query: str) -> str:
    """Convert Latinized Russian query back to approximate Cyrillic, preserving uppercase org acronyms."""
    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", query)
    out = []
    for tok in tokens:
        if not tok.isalpha() or (tok.isupper() and len(tok) <= 6) or tok in DOMAIN_ACRONYMS:
            out.append(tok)
            continue
        low = tok.lower()
        i = 0
        res = []
        while i < len(low):
            matched = False
            for lat, cyr in DIGRAPHS:
                if low.startswith(lat, i):
                    res.append(cyr)
                    i += len(lat)
                    matched = True
                    break
            if not matched:
                res.append(SINGLE_LAT.get(low[i], low[i]))
                i += 1
        cyr_word = "".join(res)
        if tok[0].isupper():
            cyr_word = cyr_word.capitalize()
        out.append(cyr_word)
    return "".join(out)


def expand_acronyms(query: str) -> str:
    """Append domain acronym expansions without duplicating terms already present."""
    additions = []
    low = query.lower()
    for acr, full in DOMAIN_ACRONYMS.items():
        if re.search(rf"\b{re.escape(acr)}\b", query) and full.lower() not in low:
            additions.append(full)
    if not additions:
        return query
    return f"{query} ({'; '.join(additions[:3])})"


def enhance_query_fast(query: str) -> str:
    """Zero-latency deterministic query normalization: translit recovery + domain acronym expansion."""
    q = (query or "").strip()
    if looks_like_ru_translit(q):
        cyr = translit_to_cyrillic(q)
        q = f"{cyr} | {q}"
    q = expand_acronyms(q)
    return q


def expand_short_query_with_titles(
    query: str,
    doc_titles: List[Tuple[str, str]],
    max_words: int = 4,
) -> Tuple[str, bool]:
    """Conditional short-query expansion (<= max_words) using matching document titles/orgs (zero LLM cost)."""
    words = [w for w in re.findall(r"[A-Za-zА-Яа-яЁёӘІҢҒҮҰҚӨҺәіңғүұқөһ0-9]+", query or "") if len(w) >= 2]
    if not words or len(words) > max_words:
        return query, False
    q_low = {w.lower()[:5] for w in words}
    best_score = 0
    best_title = ""
    for org, title in doc_titles:
        t_words = [w.lower()[:5] for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", f"{org} {title}") if len(w) >= 2]
        score = len(q_low & set(t_words))
        if score > best_score:
            best_score = score
            best_title = f"{org} {title}".strip()
    if best_score >= 1 and best_title:
        return f"{query} ({best_title})", True
    return query, False
