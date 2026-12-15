"""Multilingual BM25 tokenizer with RU/EN stopwords and Snowball stemming."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List, Optional, Set

import snowballstemmer

WORD_RE = re.compile(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ0-9]+")
CYR_RE = re.compile(r"[а-яёәіңғүұқөһ]")
LAT_RE = re.compile(r"[a-z]")

DEFAULT_STOPWORDS_RU: Set[str] = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "при", "для", "их", "чем", "без", "под", "над", "это", "этот", "эта", "эти",
}

DEFAULT_STOPWORDS_EN: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will",
    "with", "from", "were", "been", "have", "has", "had", "which", "who",
}


@lru_cache(maxsize=1)
def _get_stemmers():
    return (
        snowballstemmer.stemmer("russian"),
        snowballstemmer.stemmer("english"),
    )


def tokenize_text(
    text: str,
    mode: str = "stem",
    stopwords_ru: Optional[Iterable[str]] = None,
    stopwords_en: Optional[Iterable[str]] = None,
    use_stopwords: bool = True,
) -> List[str]:
    """Tokenize text for BM25.

    mode:
      - "plain": lowercase word tokens (minus optional stopwords)
      - "stem": Snowball Russian stemmer for Cyrillic tokens, English stemmer for Latin tokens
    """
    if not text:
        return []
    sw: Set[str] = set()
    if use_stopwords:
        sw |= set(stopwords_ru) if stopwords_ru is not None else DEFAULT_STOPWORDS_RU
        sw |= set(stopwords_en) if stopwords_en is not None else DEFAULT_STOPWORDS_EN

    raw_tokens = WORD_RE.findall(text.lower())
    tokens = [t for t in raw_tokens if t and t not in sw]
    if mode == "plain":
        return tokens
    if mode != "stem":
        raise ValueError(f"Unknown tokenization mode: {mode}")

    ru_stem, en_stem = _get_stemmers()
    stemmed: List[str] = []
    for tok in tokens:
        if CYR_RE.search(tok):
            stemmed.append(ru_stem.stemWord(tok))
        elif LAT_RE.search(tok):
            stemmed.append(en_stem.stemWord(tok))
        else:
            stemmed.append(tok)
    return stemmed
