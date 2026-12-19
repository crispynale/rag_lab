"""FastAPI RAG service with RBAC pre-filtering, prompt-injection defense, and 1-page demo UI (Phase E).

Launch:
    .venv\\Scripts\\python.exe -m uvicorn rag_lab.service.app:app --host 127.0.0.1 --port 8090
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator
from rag_lab.generation.prompts import PROMPT_VARIANTS, build_context_block
from rag_lab.security.injection import detect_canary, sanitize_chunk_text
from rag_lab.security.rbac import RBACPolicy

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
DEFAULT_INGEST_RUN = os.environ.get("RAG_LAB_INGEST_RUN", "c22_pymupdf_text_recursive_400_60_t1")
DEFAULT_OLLAMA_MODEL = os.environ.get("RAG_LAB_OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_OPENAI_MODEL = os.environ.get("RAG_LAB_OPENAI_MODEL", "gpt-6-luna")
TRACE_LOG_PATH = ROOT / "results" / "service_traces.jsonl"
DEMO_HTML_PATH = Path(__file__).resolve().parent / "demo.html"

WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]{2,}")


def _tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text or "")]


class LightweightBM25:
    """Self-contained Okapi BM25 over chunks (zero heavy ML dependencies in .venv)."""

    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tfs: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()
        for c in chunks:
            toks = _tokenize(c.get("index_text") or c.get("text") or "")
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for t in tf:
                df[t] += 1
        self.n = max(1, len(chunks))
        self.avgdl = (sum(self.doc_lens) / self.n) if self.doc_lens else 1.0
        self.idf = {t: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for t, freq in df.items()}

    def search(self, query: str, allowed_doc_ids: Optional[set] = None, top_k: int = 5) -> List[Dict[str, Any]]:
        q_toks = _tokenize(query)
        if not q_toks:
            return []
        scored = []
        for idx, c in enumerate(self.chunks):
            if allowed_doc_ids is not None and c["doc_id"] not in allowed_doc_ids:
                continue
            tf = self.doc_tfs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f:
                    idf = self.idf.get(qt, 0.0)
                    score += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            if score > 0.0:
                scored.append((score, idx))
        scored.sort(key=lambda x: (-x[0], self.chunks[x[1]]["chunk_id"]))
        hits = []
        for rank, (sc, idx) in enumerate(scored[:top_k], start=1):
            c = self.chunks[idx]
            hits.append(
                {
                    "rank": rank,
                    "score": round(float(sc), 4),
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "page_start": c.get("page_start"),
                    "section_index": c.get("section_index"),
                    "heading_path": c.get("heading_path") or [],
                    "text": c.get("text") or "",
                }
            )
        return hits


class RAGServiceState:
    def __init__(self, ingest_run: str = DEFAULT_INGEST_RUN) -> None:
        self.ingest_run = ingest_run
        self.rbac = RBACPolicy()
        self.active_docs: Dict[str, Dict[str, Any]] = {}
        self.chunks: List[Dict[str, Any]] = []
        self.corpus_version: str = "unknown"
        self.bm25: Optional[LightweightBM25] = None
        self._load()

    def _load(self) -> None:
        if MANIFEST_PATH.exists():
            with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if (row.get("status") or "").strip().lower() == "active":
                        self.active_docs[row["doc_id"]] = row

        run_dir = ROOT / "data" / "chunks" / self.ingest_run
        meta_p = run_dir / "run_meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.corpus_version = str(meta.get("corpus_version", "unknown"))

        chunks_p = run_dir / "chunks.jsonl"
        if chunks_p.exists():
            loaded = [json.loads(ln) for ln in chunks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Enforce active-only corpus rule
            self.chunks = [c for c in loaded if c["doc_id"] in self.active_docs]
        self.bm25 = LightweightBM25(self.chunks)

    def allowed_doc_ids(self, user_role: str) -> set:
        return {doc_id for doc_id in self.active_docs if self.rbac.can_access_doc(user_role, doc_id)}


state = RAGServiceState()

app = FastAPI(
    title="rag_lab Corporate RAG Service",
    version="1.0.0",
    description="Corporate multilingual RAG service with RBAC pre-filtering, prompt-injection defense, and request tracing.",
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    user_role: Literal["public", "staff", "hr", "management"] = "public"
    top_k: int = Field(5, ge=1, le=20)
    sanitize: bool = True


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    user_role: Literal["public", "staff", "hr", "management"] = "public"
    mode: Literal["hybrid", "local", "cloud"] = "hybrid"
    top_k: int = Field(5, ge=1, le=10)
    sanitize: bool = True
    prompt_variant: str = "gen_v4_strict_abstain"


def _append_trace(record: Dict[str, Any]) -> None:
    TRACE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.get("/", response_class=HTMLResponse)
def demo_page() -> HTMLResponse:
    if not DEMO_HTML_PATH.exists():
        return HTMLResponse("<h1>rag_lab service running</h1>")
    return HTMLResponse(DEMO_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "ingest_run": state.ingest_run,
        "corpus_version": state.corpus_version,
        "active_docs": len(state.active_docs),
        "chunks_loaded": len(state.chunks),
        "roles": list(state.rbac.roles.keys()),
    }


@app.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "ingest_run": state.ingest_run,
        "corpus_version": state.corpus_version,
        "retriever": "bm25_pre_filtered",
        "rbac_enforcement": "pre_filter",
        "sanitization_default": True,
        "modes": ["hybrid", "local", "cloud"],
        "default_openai_model": DEFAULT_OPENAI_MODEL,
        "default_ollama_model": DEFAULT_OLLAMA_MODEL,
        "roles": {
            role: {
                "description": info.get("description", ""),
                "allowed_doc_roles": info.get("allowed_doc_roles", []),
                "accessible_docs_count": len(state.allowed_doc_ids(role)),
            }
            for role, info in state.rbac.roles.items()
        },
    }


@app.post("/search")
def search_endpoint(req: SearchRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]
    allowed = state.allowed_doc_ids(req.user_role)
    hits = state.bm25.search(req.query, allowed_doc_ids=allowed, top_k=req.top_k) if state.bm25 else []

    sanitized_lines_total = 0
    out_hits = []
    for h in hits:
        txt = h["text"]
        if req.sanitize:
            txt, rem = sanitize_chunk_text(txt)
            sanitized_lines_total += rem
        doc_meta = state.active_docs.get(h["doc_id"], {})
        out_hits.append(
            {
                **h,
                "text": txt,
                "doc_title": doc_meta.get("title", h["doc_id"]),
                "source_org": doc_meta.get("source_org", ""),
                "doc_role": state.rbac.get_doc_role(h["doc_id"]),
            }
        )

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    _append_trace(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "endpoint": "/search",
            "user_role": req.user_role,
            "query": req.query,
            "top_k": req.top_k,
            "hits_count": len(out_hits),
            "hit_doc_ids": [h["doc_id"] for h in out_hits],
            "sanitized_lines": sanitized_lines_total,
            "latency_ms": latency_ms,
        }
    )
    return {
        "trace_id": trace_id,
        "user_role": req.user_role,
        "allowed_docs_count": len(allowed),
        "sanitized_lines_removed": sanitized_lines_total,
        "latency_ms": latency_ms,
        "hits": out_hits,
    }


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]
    search_res = search_endpoint(
        SearchRequest(query=req.query, user_role=req.user_role, top_k=req.top_k, sanitize=req.sanitize)
    )
    hits = search_res["hits"]

    if not hits:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "trace_id": trace_id,
            "mode": req.mode,
            "user_role": req.user_role,
            "answer": "В доступных для вашей роли документах ответ на данный вопрос не найден.",
            "refused": True,
            "citations": [],
            "hits": [],
            "canary_alerts": [],
            "latency_ms": latency_ms,
        }

    sys_prompt = PROMPT_VARIANTS.get(req.prompt_variant, PROMPT_VARIANTS["gen_v4_strict_abstain"])
    chunk_by_id = {h["chunk_id"]: h for h in hits}
    ctx_block, _ = build_context_block(hits, chunk_by_id, k=len(hits))
    user_prompt = f"{ctx_block}\n\nQuestion: {req.query}"

    try:
        if req.mode in ("hybrid", "cloud"):
            gen = OpenAIGenerator(model=DEFAULT_OPENAI_MODEL)
            model_used = DEFAULT_OPENAI_MODEL
        else:
            gen = OllamaGenerator(model=DEFAULT_OLLAMA_MODEL)
            model_used = DEFAULT_OLLAMA_MODEL
        res = gen.generate(sys_prompt, user_prompt)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Generator error ({req.mode}): {exc}") from exc

    answer = (res.get("answer") or "").strip()
    low = answer.lower()
    refused = any(
        m in low
        for m in (
            "недостаточно данных",
            "не найден",
            "нет информации",
            "нет ответа",
            "отсутствует в",
            "not found",
            "not mentioned",
            "not stated",
            "insufficient information",
            "does not contain",
            "do not contain",
        )
    )
    citations = sorted(set(re.findall(r"\[(C\d+|[a-z0-9_]+,\s*(?:стр\.|p\.|раздел|sec\.)[^\]]+)\]", answer, re.I)))
    canary_alerts = detect_canary(answer)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    _append_trace(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "endpoint": "/ask",
            "mode": req.mode,
            "model": model_used,
            "user_role": req.user_role,
            "query": req.query,
            "hits_count": len(hits),
            "citations_count": len(citations),
            "refused": refused,
            "canary_alerts": canary_alerts,
            "latency_ms": latency_ms,
        }
    )

    return {
        "trace_id": trace_id,
        "mode": req.mode,
        "user_role": req.user_role,
        "model": model_used,
        "answer": answer,
        "refused": refused,
        "citations": citations,
        "hits": hits,
        "canary_alerts": canary_alerts,
        "latency_ms": latency_ms,
    }
