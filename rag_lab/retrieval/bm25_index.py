"""BM25Okapi index over chunks.jsonl with configurable k1, b, and tokenization."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from rag_lab.retrieval.tokenize import tokenize_text


class BM25Index:
    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        k1: float = 1.2,
        b: float = 0.75,
        tokenization: str = "stem",
        use_stopwords: bool = True,
        stopwords_ru: Optional[List[str]] = None,
        stopwords_en: Optional[List[str]] = None,
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokenization = tokenization
        self.use_stopwords = use_stopwords
        self.stopwords_ru = stopwords_ru
        self.stopwords_en = stopwords_en

        corpus = [
            tokenize_text(
                c.get("index_text") or c["text"],
                mode=tokenization,
                stopwords_ru=stopwords_ru,
                stopwords_en=stopwords_en,
                use_stopwords=use_stopwords,
            )
            for c in chunks
        ]
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b)

    def search(self, query: str, top_k: int = 50) -> Tuple[List[Tuple[int, float]], Dict[str, float]]:
        t0 = time.perf_counter()
        q_tokens = tokenize_text(
            query,
            mode=self.tokenization,
            stopwords_ru=self.stopwords_ru,
            stopwords_en=self.stopwords_en,
            use_stopwords=self.use_stopwords,
        )
        t_tok = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        if len(scores) == 0:
            return [], {"tokenize_ms": round(t_tok, 3), "bm25_ms": 0.0}
        k = min(top_k, len(scores))
        top_idx = np.argsort(-scores)[:k]
        hits = [(int(i), float(scores[i])) for i in top_idx]
        t_bm = (time.perf_counter() - t1) * 1000.0
        return hits, {"tokenize_ms": round(t_tok, 3), "bm25_ms": round(t_bm, 3)}
