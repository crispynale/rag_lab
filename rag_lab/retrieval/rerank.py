"""Rerankers: none | bge_m3 (BAAI/bge-reranker-v2-m3 fp16 GPU) | flashrank (Avara model)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
BGE_M3_MODEL = "BAAI/bge-reranker-v2-m3"
# Verified in Avara_Widget/backend/rag_manager.py:144
AVARA_FLASHRANK_MODEL = "ms-marco-MiniLM-L-12-v2"

_RERANKER_CACHE: Dict[str, Any] = {}


def _get_bge_m3(device: str):
    key = f"bge_m3:{device}"
    if key not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder

        model_kwargs = {"torch_dtype": torch.float16} if device.startswith("cuda") else {}
        _RERANKER_CACHE[key] = CrossEncoder(
            BGE_M3_MODEL,
            device=device,
            model_kwargs=model_kwargs,
            max_length=512,
        )
    return _RERANKER_CACHE[key]


def _get_flashrank():
    key = "flashrank"
    if key not in _RERANKER_CACHE:
        from flashrank import Ranker

        cache_dir = ROOT / "data" / "index" / "_flashrank_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        _RERANKER_CACHE[key] = Ranker(model_name=AVARA_FLASHRANK_MODEL, cache_dir=str(cache_dir))
    return _RERANKER_CACHE[key]


def rerank_candidates(
    query: str,
    candidates: List[Tuple[int, float, Dict[str, float]]],
    chunks: List[Dict[str, Any]],
    mode: str = "none",
    top_n: int = 30,
    batch_size: int = 16,
) -> Tuple[List[Tuple[int, float, Dict[str, float]]], float, float]:
    """Rerank top_n candidates. Returns (reranked_candidates, elapsed_ms, peak_vram_mb)."""
    if mode == "none" or not candidates:
        return candidates, 0.0, 0.0

    head = candidates[:top_n]
    tail = candidates[top_n:]
    t0 = time.perf_counter()
    peak_vram_mb = 0.0

    if mode == "bge_m3":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ce = _get_bge_m3(device)
        pairs = [(query, chunks[idx].get("index_text") or chunks[idx]["text"]) for idx, _, _ in head]
        scores = ce.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        if device == "cuda":
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

        rescored = []
        for (idx, prev_sc, brk), new_sc in zip(head, scores):
            nb = dict(brk)
            nb["pre_rerank"] = prev_sc
            nb["bge_m3"] = float(new_sc)
            rescored.append((idx, float(new_sc), nb))
        rescored.sort(key=lambda x: -x[1])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return rescored + tail, round(elapsed_ms, 3), peak_vram_mb

    if mode == "flashrank":
        from flashrank import RerankRequest

        ranker = _get_flashrank()
        passages = [
            {"id": str(i), "text": chunks[idx].get("index_text") or chunks[idx]["text"]}
            for i, (idx, _, _) in enumerate(head)
        ]
        rr = ranker.rerank(RerankRequest(query=query, passages=passages))
        rescored = []
        for item in rr:
            pos = int(item["id"])
            idx, prev_sc, brk = head[pos]
            nb = dict(brk)
            nb["pre_rerank"] = prev_sc
            nb["flashrank"] = float(item["score"])
            rescored.append((idx, float(item["score"]), nb))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return rescored + tail, round(elapsed_ms, 3), 0.0

    raise ValueError(f"Unknown rerank mode: {mode}")
