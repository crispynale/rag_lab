"""Dense FAISS IndexFlatIP index using intfloat/multilingual-e5-small on GPU (fp16) with disk caching."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DENSE_MODEL = "intfloat/multilingual-e5-small"

_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}


def format_e5_passage(text: str, model_name: str = DEFAULT_DENSE_MODEL) -> str:
    if "e5" in model_name.lower():
        return f"passage: {text}"
    return text


def format_e5_query(text: str, model_name: str = DEFAULT_DENSE_MODEL) -> str:
    if "e5" in model_name.lower():
        return f"query: {text}"
    return text


def compute_corpus_cache_hash(chunks: List[Dict[str, Any]], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for ch in chunks:
        h.update(b"\x00")
        h.update(ch["chunk_id"].encode("utf-8"))
        h.update(b"\x01")
        h.update((ch.get("index_text") or ch["text"]).encode("utf-8"))
    return h.hexdigest()[:16]


def _get_encoder(model_name: str, device: str, use_fp16: bool = True):
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        model_kwargs = {"torch_dtype": torch.float16} if (use_fp16 and device.startswith("cuda")) else {}
        enc = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
        _MODEL_CACHE[key] = enc
    return _MODEL_CACHE[key]


class DenseIndex:
    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        run_id: str,
        model_name: str = DEFAULT_DENSE_MODEL,
        batch_size: int = 32,
        use_fp16: bool = True,
        index_root: Optional[Path] = None,
        encoder: Any = None,
    ) -> None:
        self.chunks = chunks
        self.run_id = run_id
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = use_fp16 and self.device == "cuda"
        self._encoder = encoder
        self.cache_hit = False
        self.build_time_s = 0.0
        self.peak_vram_mb = 0.0

        base_root = index_root or (ROOT / "data" / "index")
        model_slug = model_name.replace("/", "_").replace("\\", "_")
        self.cache_dir = base_root / run_id / model_slug
        self.cache_hash = compute_corpus_cache_hash(chunks, model_name)

        self.embeddings = self._load_or_compute_embeddings()
        dim = int(self.embeddings.shape[1])
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = _get_encoder(self.model_name, self.device, use_fp16=self.use_fp16)
        return self._encoder

    def _load_or_compute_embeddings(self) -> np.ndarray:
        emb_path = self.cache_dir / f"emb_{self.cache_hash}.npy"
        meta_path = self.cache_dir / f"meta_{self.cache_hash}.json"
        if emb_path.exists() and meta_path.exists():
            arr = np.load(emb_path).astype(np.float32)
            if arr.shape[0] == len(self.chunks):
                self.cache_hit = True
                return np.ascontiguousarray(arr)

        t0 = time.perf_counter()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        passages = [format_e5_passage(c.get("index_text") or c["text"], self.model_name) for c in self.chunks]
        vecs = self.encoder.encode(
            passages,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vecs = np.ascontiguousarray(np.asarray(vecs, dtype=np.float32))
        if self.device == "cuda":
            self.peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        self.build_time_s = round(time.perf_counter() - t0, 3)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(emb_path, vecs)
        meta_path.write_text(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "model_name": self.model_name,
                    "cache_hash": self.cache_hash,
                    "n_chunks": len(self.chunks),
                    "dim": int(vecs.shape[1]),
                    "device": self.device,
                    "fp16": self.use_fp16,
                    "build_time_s": self.build_time_s,
                    "peak_vram_mb": self.peak_vram_mb,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return vecs

    def search(self, query: str, top_k: int = 50) -> Tuple[List[Tuple[int, float]], Dict[str, float]]:
        t0 = time.perf_counter()
        q_text = format_e5_query(query, self.model_name)
        q_vec = self.encoder.encode(
            [q_text],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if self.device == "cuda":
            self.peak_vram_mb = max(
                self.peak_vram_mb,
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            )
        q_vec = np.ascontiguousarray(np.asarray(q_vec, dtype=np.float32))
        t_emb = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        k = min(top_k, len(self.chunks))
        scores, idxs = self.index.search(q_vec, k)
        hits = [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]
        t_search = (time.perf_counter() - t1) * 1000.0
        return hits, {"embed_query_ms": round(t_emb, 3), "dense_ms": round(t_search, 3)}
