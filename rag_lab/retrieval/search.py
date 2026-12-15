"""Unified search interface and per-query trace logger."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from rag_lab.retrieval.bm25_index import BM25Index
from rag_lab.retrieval.dense_index import DEFAULT_DENSE_MODEL, DenseIndex
from rag_lab.retrieval.hybrid import fuse_rrf, fuse_weighted
from rag_lab.retrieval.rerank import rerank_candidates

ROOT = Path(__file__).resolve().parent.parent.parent


def load_chunks_jsonl(run_id: str) -> List[Dict[str, Any]]:
    path = ROOT / "data" / "chunks" / run_id / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"chunks.jsonl not found for run_id={run_id}: {path}")
    out = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def config_hash(cfg: Dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class RetrievalEngine:
    def __init__(self, ingest_run_id: str, retrieval_cfg: Dict[str, Any]) -> None:
        self.ingest_run_id = ingest_run_id
        self.cfg = dict(retrieval_cfg)
        self.cfg_hash = config_hash({"ingest_run_id": ingest_run_id, **self.cfg})
        self.chunks = load_chunks_jsonl(ingest_run_id)
        self.mode = self.cfg.get("mode", "hybrid")  # bm25 | dense | hybrid
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.bm25: Optional[BM25Index] = None
        self.dense: Optional[DenseIndex] = None

        if self.mode in ("bm25", "hybrid"):
            bm_cfg = self.cfg.get("bm25") or {}
            self.bm25 = BM25Index(
                self.chunks,
                k1=float(bm_cfg.get("k1", 1.2)),
                b=float(bm_cfg.get("b", 0.75)),
                tokenization=str(bm_cfg.get("tokenization", "stem")),
                use_stopwords=bool(bm_cfg.get("use_stopwords", True)),
                stopwords_ru=bm_cfg.get("stopwords_ru"),
                stopwords_en=bm_cfg.get("stopwords_en"),
            )

        if self.mode in ("dense", "hybrid"):
            dn_cfg = self.cfg.get("dense") or {}
            self.dense = DenseIndex(
                self.chunks,
                run_id=ingest_run_id,
                model_name=str(dn_cfg.get("model_name", DEFAULT_DENSE_MODEL)),
                batch_size=int(dn_cfg.get("batch_size", 32)),
                use_fp16=bool(dn_cfg.get("fp16", True)),
            )

    def search(
        self,
        query: str,
        top_k: int = 20,
        trace_file: Optional[Path] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        cand_depth = int(self.cfg.get("candidate_depth", 50))
        timings: Dict[str, float] = {
            "tokenize_ms": 0.0,
            "bm25_ms": 0.0,
            "embed_query_ms": 0.0,
            "dense_ms": 0.0,
            "fusion_ms": 0.0,
            "rerank_ms": 0.0,
        }
        peak_vram_mb = self.dense.peak_vram_mb if self.dense else 0.0

        bm_hits: List[Tuple[int, float]] = []
        dn_hits: List[Tuple[int, float]] = []

        if self.bm25 is not None:
            bm_hits, bm_t = self.bm25.search(query, top_k=cand_depth)
            timings["tokenize_ms"] = bm_t["tokenize_ms"]
            timings["bm25_ms"] = bm_t["bm25_ms"]

        if self.dense is not None:
            dn_hits, dn_t = self.dense.search(query, top_k=cand_depth)
            timings["embed_query_ms"] = dn_t["embed_query_ms"]
            timings["dense_ms"] = dn_t["dense_ms"]

        t_f0 = time.perf_counter()
        if self.mode == "bm25":
            merged = [(i, s, {"bm25_raw": s}) for i, s in bm_hits]
            src_label = "bm25"
        elif self.mode == "dense":
            merged = [(i, s, {"dense_raw": s}) for i, s in dn_hits]
            src_label = "dense"
        else:
            hyb = self.cfg.get("hybrid") or {}
            fusion = str(hyb.get("fusion", "rrf"))
            if fusion == "rrf":
                merged = fuse_rrf(bm_hits, dn_hits, k=int(hyb.get("rrf_k", 60)), top_k=cand_depth)
                src_label = "hybrid_rrf"
            elif fusion == "weighted":
                merged = fuse_weighted(bm_hits, dn_hits, alpha=float(hyb.get("alpha", 0.7)), top_k=cand_depth)
                src_label = "hybrid_weighted"
            else:
                raise ValueError(f"Unknown fusion: {fusion}")
        timings["fusion_ms"] = round((time.perf_counter() - t_f0) * 1000.0, 3)

        rerank_mode = str(self.cfg.get("rerank", "none"))
        rerank_top_n = int(self.cfg.get("rerank_top_n", 30))
        final_cands, rr_ms, rr_vram = rerank_candidates(
            query, merged, self.chunks, mode=rerank_mode, top_n=rerank_top_n
        )
        timings["rerank_ms"] = rr_ms
        peak_vram_mb = max(peak_vram_mb, rr_vram)
        if rerank_mode != "none":
            src_label = f"{src_label}+{rerank_mode}"

        results: List[Dict[str, Any]] = []
        for rank, (idx, sc, brk) in enumerate(final_cands[:top_k], start=1):
            ch = self.chunks[idx]
            results.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "rank": rank,
                    "score": round(float(sc), 6),
                    "source": src_label,
                    "score_breakdown": {k: round(float(v), 6) for k, v in brk.items()},
                }
            )

        trace = {
            "query": query,
            "config_hash": self.cfg_hash,
            "top_20": results[:20],
            "timings_ms": timings,
            "device": self.device,
            "peak_vram_mb": peak_vram_mb,
        }
        if trace_file is not None:
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            with trace_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(trace, ensure_ascii=False) + "\n")

        return results, trace


def search(query: str, config: Dict[str, Any], top_k: int = 20) -> List[Dict[str, Any]]:
    """Stateless convenience entry point: search(query, config)."""
    engine = RetrievalEngine(config["ingest_run_id"], config)
    hits, _ = engine.search(query, top_k=top_k)
    return hits
