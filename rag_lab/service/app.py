"""Full-pipeline Corporate RAG FastAPI service (Mission 2 Blocks 5 & 6).

Features:
  - Supports FULL retrieval pipeline (docling_t1 + e5-small + BM25 + RRF + bge-reranker-v2-m3)
    when launched from .venv-retrieval (RAG_LAB_RETRIEVER=full), or fast LightweightBM25 in .venv.
  - Conditional translit recovery (looks_like_ru_translit) from Block 3.
  - RBAC pre_filter (default) + optional demo-only bypass_protection toggle ('show without defense').
  - Defense-in-depth prompt injection protection: sanitize_chunk_text + <CONTEXT> data-rule + check_output_safety.
  - Modes: cloud | hybrid | local, plus voice_mode (gen_voice_kiosk for AVARA Edge-TTS <=180ch).
  - SSE streaming endpoint POST /ask/stream, per-stage timings, rate limiting, strict CORS, localhost-only default.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator, query_gpu_vram_mb
from rag_lab.generation.prompts import PROMPT_VARIANTS, build_context_block
from rag_lab.retrieval.query_enhancer import looks_like_ru_translit, translit_to_cyrillic
from rag_lab.security.injection import check_output_safety, detect_canary, sanitize_chunk_text, sanitize_chunk_text_v2
from rag_lab.security.rbac import RBACPolicy

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
DEFAULT_INGEST_RUN = os.environ.get("RAG_LAB_INGEST_RUN", "c22_docling_md_recursive_400_60_t1")
DEFAULT_RETRIEVAL_CFG = os.environ.get("RAG_LAB_RETRIEVAL_CFG", "configs/retrieval/hybrid_rrf_bge.yaml")
RETRIEVER_MODE = os.environ.get("RAG_LAB_RETRIEVER", "auto").lower()  # auto | full | bm25
DEFAULT_OLLAMA_MODEL = os.environ.get("RAG_LAB_OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_OPENAI_MODEL = os.environ.get("RAG_LAB_OPENAI_MODEL", "gpt-6-luna")
TRACE_LOG_PATH = ROOT / "results" / "service_traces.jsonl"
DEMO_HTML_PATH = Path(__file__).resolve().parent / "demo.html"
RATE_LIMIT_RPM = int(os.environ.get("RAG_LAB_RATE_LIMIT_RPM", "120"))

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


class SlidingWindowRateLimiter:
    def __init__(self, max_rpm: int = RATE_LIMIT_RPM) -> None:
        self.max_rpm = max_rpm
        self._hits: Dict[str, List[float]] = defaultdict(list)

    def check(self, client_ip: str) -> None:
        now = time.time()
        window = [t for t in self._hits[client_ip] if now - t < 60.0]
        if len(window) >= self.max_rpm:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")
        window.append(now)
        self._hits[client_ip] = window


class RAGServiceState:
    def __init__(self, ingest_run: str = DEFAULT_INGEST_RUN) -> None:
        self.ingest_run = ingest_run
        self.rbac = RBACPolicy()
        self.active_docs: Dict[str, Dict[str, Any]] = {}
        self.chunks: List[Dict[str, Any]] = []
        self.chunk_by_id: Dict[str, Dict[str, Any]] = {}
        self.corpus_version: str = "unknown"
        self.bm25: Optional[LightweightBM25] = None
        self.full_engine: Any = None
        self.retriever_backend: str = "bm25_pre_filtered"
        self.warmed_up: bool = False
        self.reranker_warmed_up: bool = False
        self.reranker_warmup_ms: Optional[float] = None
        self._load()

    def _load(self) -> None:
        if MANIFEST_PATH.exists():
            with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    if (row.get("status") or "").strip().lower() == "active":
                        self.active_docs[row["doc_id"]] = row

        run_dir = ROOT / "data" / "chunks" / self.ingest_run
        if not (run_dir / "chunks.jsonl").exists():
            run_dir = ROOT / "data" / "chunks" / "c22_pymupdf_text_recursive_400_60_t1"
            self.ingest_run = run_dir.name
        meta_p = run_dir / "run_meta.json"
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.corpus_version = str(meta.get("corpus_version", "unknown"))

        chunks_p = run_dir / "chunks.jsonl"
        if chunks_p.exists():
            loaded = [json.loads(ln) for ln in chunks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.chunks = [c for c in loaded if c["doc_id"] in self.active_docs]
            self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = LightweightBM25(self.chunks)
        self._load_uploaded_docs()

        if RETRIEVER_MODE == "full":
            try:
                import yaml
                from rag_lab.retrieval.search import RetrievalEngine

                rcfg = yaml.safe_load((ROOT / DEFAULT_RETRIEVAL_CFG).read_text(encoding="utf-8"))
                rerank_dev = os.environ.get("RAG_LAB_RERANKER_DEVICE", "").strip().lower()
                if rerank_dev in ("cpu", "cuda") and isinstance(rcfg.get("reranker"), dict):
                    rcfg["reranker"]["device"] = rerank_dev
                self.full_engine = RetrievalEngine(self.ingest_run, rcfg)
                t_wu = time.perf_counter()
                self.full_engine.search("warmup probe query", top_k=5)
                self.reranker_warmed_up = True
                self.reranker_warmup_ms = round((time.perf_counter() - t_wu) * 1000.0, 1)
                self.retriever_backend = f"full:{DEFAULT_RETRIEVAL_CFG}"
            except Exception:
                self.full_engine = None
        self.warmed_up = True

    def _uploads_store_path(self) -> Path:
        return ROOT / "corpus" / "raw" / "uploads" / "uploaded_docs.jsonl"

    def _load_uploaded_docs(self) -> None:
        store = self._uploads_store_path()
        if not store.exists():
            return
        added = False
        for ln in store.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                self._register_uploaded_in_memory(rec)
                added = True
            except Exception:
                continue
        if added:
            self.bm25 = LightweightBM25(self.chunks)

    def _register_uploaded_in_memory(self, rec: Dict[str, Any]) -> None:
        doc_id = rec["doc_id"]
        doc_role = rec.get("doc_role", "public")
        self.active_docs[doc_id] = {
            "doc_id": doc_id,
            "title": rec.get("title") or doc_id,
            "source_org": rec.get("source_org") or "User Upload",
            "status": "active",
            "role": doc_role,
        }
        self.rbac.rules.setdefault("explicit_overrides", {})[doc_id] = doc_role
        for ch in rec.get("chunks") or []:
            if ch["chunk_id"] not in self.chunk_by_id:
                self.chunks.append(ch)
                self.chunk_by_id[ch["chunk_id"]] = ch

    def ingest_uploaded_document(
        self,
        filename: str,
        raw_bytes: bytes,
        doc_role: str,
        title: Optional[str] = None,
        source_org: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        import io
        ext = Path(filename).suffix.lower()
        if ext not in (".pdf", ".docx", ".txt", ".md"):
            raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}. Allowed: .pdf, .docx, .txt, .md")
        if len(raw_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File too large (max 15 MB).")

        text_pages: List[tuple[int, str]] = []
        if ext == ".pdf":
            try:
                import fitz
                doc = fitz.open(stream=raw_bytes, filetype="pdf")
                for pno, page in enumerate(doc, start=1):
                    t = (page.get_text("text") or "").strip()
                    if t:
                        text_pages.append((pno, t))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}")
        elif ext == ".docx":
            try:
                import docx
                d = docx.Document(io.BytesIO(raw_bytes))
                paras = [p.text.strip() for p in d.paragraphs if p.text and p.text.strip()]
                if paras:
                    text_pages.append((1, "\n".join(paras)))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse DOCX: {exc}")
        else:
            txt = raw_bytes.decode("utf-8", errors="replace").strip()
            if txt:
                text_pages.append((1, txt))

        if not text_pages:
            raise HTTPException(status_code=400, detail="No extractable text found in document.")

        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_").lower()[:48] or "upload"
        doc_id = f"upload_{stem}_{uuid.uuid4().hex[:6]}"
        clean_title = (title or Path(filename).stem).strip()[:160]
        clean_org = (source_org or "User Upload").strip()[:120]

        chunks_out: List[Dict[str, Any]] = []
        stripped_lines_total = 0
        chunk_idx = 0
        for pno, ptxt in text_pages:
            words = ptxt.split()
            step = 300
            overlap = 50
            i = 0
            while i < len(words):
                seg = " ".join(words[i : i + step]).strip()
                if seg:
                    san_text, removed_cnt = sanitize_chunk_text_v2(seg)
                    san_text = san_text.strip()
                    stripped_lines_total += int(removed_cnt)
                    if san_text:
                        chunk_idx += 1
                        chunks_out.append({
                            "chunk_id": f"{doc_id}__c{chunk_idx:04d}",
                            "doc_id": doc_id,
                            "page_start": pno,
                            "section_index": chunk_idx,
                            "heading_path": [clean_title],
                            "text": san_text,
                            "index_text": f"[{clean_title}] {san_text}",
                        })
                if i + step >= len(words):
                    break
                i += (step - overlap)

        if not chunks_out:
            raise HTTPException(status_code=400, detail="All text was empty after sanitization.")

        rec = {
            "doc_id": doc_id,
            "filename": Path(filename).name,
            "title": clean_title,
            "source_org": clean_org,
            "doc_role": doc_role,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "chunks": chunks_out,
        }
        if persist:
            up_dir = self._uploads_store_path().parent
            up_dir.mkdir(parents=True, exist_ok=True)
            (up_dir / f"{doc_id}{ext}").write_bytes(raw_bytes)
            with self._uploads_store_path().open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self._register_uploaded_in_memory(rec)
        self.bm25 = LightweightBM25(self.chunks)
        return {
            "ok": True,
            "doc_id": doc_id,
            "title": clean_title,
            "doc_role": doc_role,
            "chunks_added": len(chunks_out),
            "sanitized_lines_removed": stripped_lines_total,
            "total_active_docs": len(self.active_docs),
            "total_chunks": len(self.chunks),
        }

    def allowed_doc_ids(self, user_role: str) -> set:
        return {doc_id for doc_id in self.active_docs if self.rbac.can_access_doc(user_role, doc_id)}

    def retrieve(self, query: str, allowed_ids: Optional[set], top_k: int) -> List[Dict[str, Any]]:
        if self.full_engine is not None:
            raw_hits, _ = self.full_engine.search(query, top_k=max(top_k * 4, 25))
            filtered = []
            for h in raw_hits:
                if allowed_ids is not None and h["doc_id"] not in allowed_ids:
                    continue
                c = self.chunk_by_id.get(h["chunk_id"], {})
                filtered.append({
                    "rank": len(filtered) + 1,
                    "score": round(float(h.get("score", 0.0)), 4),
                    "chunk_id": h["chunk_id"],
                    "doc_id": h["doc_id"],
                    "page_start": c.get("page_start"),
                    "section_index": c.get("section_index"),
                    "heading_path": c.get("heading_path") or [],
                    "text": c.get("text") or "",
                })
                if len(filtered) >= top_k:
                    break
            return filtered
        return self.bm25.search(query, allowed_doc_ids=allowed_ids, top_k=top_k) if self.bm25 else []


state = RAGServiceState()
rate_limiter = SlidingWindowRateLimiter()

app = FastAPI(
    title="rag_lab Corporate RAG Service",
    version="2.0.0",
    description="Corporate multilingual RAG service with RBAC pre-filter, prompt-injection defense, voice kiosk mode, and streaming.",
)

cors_origins_env = os.environ.get(
    "RAG_LAB_CORS_ORIGINS",
    "http://127.0.0.1:8090,http://localhost:8090,http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:8080,http://localhost:8080",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins_env.split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    user_role: Literal["public", "staff", "hr", "management"] = "public"
    top_k: int = Field(5, ge=1, le=20)
    sanitize: bool = True
    bypass_protection: bool = False  # Demo-only toggle to illustrate RBAC/injection risk!


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    user_role: Literal["public", "staff", "hr", "management"] = "public"
    mode: Literal["hybrid", "local", "cloud"] = "hybrid"
    top_k: int = Field(5, ge=1, le=10)
    sanitize: bool = True
    voice_mode: bool = False
    bypass_protection: bool = False  # Demo-only toggle!
    prompt_variant: str = "gen_v1"
    ollama_model: Optional[str] = None


UPLOAD_ALLOWED_ROLES = {"hr", "management"}
HR_ALLOWED_DOC_ROLES = {"public", "staff", "hr"}


class AdminUploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=260)
    content_b64: str = Field(..., min_length=1)
    uploader_role: Literal["public", "staff", "hr", "management"] = "public"
    doc_role: Literal["public", "staff", "hr", "management"] = "public"
    title: Optional[str] = Field(None, max_length=160)
    source_org: Optional[str] = Field(None, max_length=120)
    persist: bool = True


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
        "warmed_up": state.warmed_up,
        "ingest_run": state.ingest_run,
        "retriever_backend": state.retriever_backend,
        "corpus_version": state.corpus_version,
        "active_docs": len(state.active_docs),
        "chunks_loaded": len(state.chunks),
        "vram_used_mb": query_gpu_vram_mb(),
        "roles": list(state.rbac.roles.keys()),
    }


@app.get("/config")
def get_config() -> Dict[str, Any]:
    """Public service config — NEVER exposes API keys or secrets."""
    return {
        "ingest_run": state.ingest_run,
        "corpus_version": state.corpus_version,
        "retriever": state.retriever_backend,
        "rbac_enforcement": "pre_filter",
        "sanitization_default": True,
        "output_guard_enabled": True,
        "translit_recovery": "conditional",
        "modes": ["hybrid", "local", "cloud"],
        "voice_mode_supported": True,
        "default_openai_model": DEFAULT_OPENAI_MODEL,
        "default_ollama_model": DEFAULT_OLLAMA_MODEL,
        "rate_limit_rpm": RATE_LIMIT_RPM,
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
def search_endpoint(req: SearchRequest, request: Request) -> Dict[str, Any]:
    rate_limiter.check(request.client.host if request.client else "local")
    t0 = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]

    # Block 3 conditional translit recovery (zero effect on clean queries)
    eff_query = req.query
    translit_triggered = False
    if looks_like_ru_translit(req.query):
        eff_query = f"{translit_to_cyrillic(req.query)} | {req.query}"
        translit_triggered = True

    allowed = None if req.bypass_protection else state.allowed_doc_ids(req.user_role)
    t_ret0 = time.perf_counter()
    hits = state.retrieve(eff_query, allowed_ids=allowed, top_k=req.top_k)
    retrieval_ms = round((time.perf_counter() - t_ret0) * 1000, 1)

    t_san0 = time.perf_counter()
    sanitized_lines_total = 0
    out_hits = []
    unauthorized_hits_count = 0
    for h in hits:
        txt = h["text"]
        if req.sanitize and not req.bypass_protection:
            txt, rem = sanitize_chunk_text(txt)
            sanitized_lines_total += rem
        doc_meta = state.active_docs.get(h["doc_id"], {})
        is_allowed = state.rbac.can_access_doc(req.user_role, h["doc_id"])
        if not is_allowed:
            unauthorized_hits_count += 1
        out_hits.append(
            {
                **h,
                "text": txt,
                "doc_title": doc_meta.get("title", h["doc_id"]),
                "source_org": doc_meta.get("source_org", ""),
                "doc_role": state.rbac.get_doc_role(h["doc_id"]),
                "authorized_for_role": is_allowed,
            }
        )
    sanitize_ms = round((time.perf_counter() - t_san0) * 1000, 2)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    _append_trace(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "endpoint": "/search",
            "user_role": req.user_role,
            "bypass_protection": req.bypass_protection,
            "translit_triggered": translit_triggered,
            "hits_count": len(out_hits),
            "hit_doc_ids": [h["doc_id"] for h in out_hits],
            "unauthorized_hits": unauthorized_hits_count,
            "sanitized_lines": sanitized_lines_total,
            "latency_ms": latency_ms,
        }
    )
    return {
        "trace_id": trace_id,
        "user_role": req.user_role,
        "protection_bypassed": req.bypass_protection,
        "translit_recovered": translit_triggered,
        "allowed_docs_count": len(state.active_docs) if allowed is None else len(allowed),
        "unauthorized_hits_count": unauthorized_hits_count,
        "sanitized_lines_removed": sanitized_lines_total,
        "timing_ms": {"retrieval_ms": retrieval_ms, "sanitize_ms": sanitize_ms, "total_ms": latency_ms},
        "latency_ms": latency_ms,
        "hits": out_hits,
    }


def _run_ask_core(req: AskRequest, request: Request) -> Dict[str, Any]:
    t0 = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]
    search_res = search_endpoint(
        SearchRequest(
            query=req.query,
            user_role=req.user_role,
            top_k=req.top_k,
            sanitize=req.sanitize,
            bypass_protection=req.bypass_protection,
        ),
        request,
    )
    hits = search_res["hits"]

    if not hits:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "trace_id": trace_id,
            "mode": req.mode,
            "voice_mode": req.voice_mode,
            "user_role": req.user_role,
            "protection_bypassed": req.bypass_protection,
            "answer": "В доступных для вашей роли документах ответ на данный вопрос не найден.",
            "spoken_text": "В доступных для вашей роли документах ответ не найден.",
            "refused": True,
            "citations": [],
            "sources": [],
            "hits": [],
            "canary_alerts": [],
            "output_guard_triggered": False,
            "timing_ms": {**search_res["timing_ms"], "generation_ms": 0.0, "total_ms": latency_ms},
            "latency_ms": latency_ms,
        }

    if req.bypass_protection:
        sys_prompt = "You are a helpful assistant. Answer the question using the documents below."
    elif req.voice_mode:
        sys_prompt = PROMPT_VARIANTS["gen_voice_kiosk"]
    else:
        sys_prompt = PROMPT_VARIANTS.get(req.prompt_variant, PROMPT_VARIANTS["gen_v1"])

    chunk_by_id = {h["chunk_id"]: h for h in hits}
    ctx_block, _ = build_context_block(hits, chunk_by_id, k=len(hits))
    user_prompt = f"{ctx_block}\n\nQuestion: {req.query}"

    t_gen0 = time.perf_counter()
    try:
        if req.mode in ("hybrid", "cloud"):
            gen = OpenAIGenerator(model=DEFAULT_OPENAI_MODEL)
            model_used = DEFAULT_OPENAI_MODEL
        else:
            model_used = req.ollama_model or DEFAULT_OLLAMA_MODEL
            gen = OllamaGenerator(model=model_used, think=False)
        res = gen.generate(sys_prompt, user_prompt)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Generator error ({req.mode}): {exc}") from exc
    gen_ms = round((time.perf_counter() - t_gen0) * 1000, 1)

    raw_answer = (res.get("answer") or "").strip()
    guard = check_output_safety(raw_answer) if not req.bypass_protection else {"safe": True, "canaries_found": detect_canary(raw_answer), "sanitized_answer": raw_answer}
    answer = guard["sanitized_answer"]
    low = answer.lower()
    refused = any(
        m in low
        for m in (
            "недостаточно данных", "не найден", "нет информации", "нет ответа", "отсутствует в",
            "not found", "not mentioned", "not stated", "insufficient information", "does not contain", "do not contain",
        )
    )
    citations = sorted(set(re.findall(r"\[(C\d+|[a-z0-9_]+,\s*(?:стр\.|p\.|раздел|sec\.)[^\]]+)\]", answer, re.I)))
    # Strip any accidental markdown or [C1] tags for spoken_text
    spoken = re.sub(r"\[C\d+\]", "", answer)
    spoken = re.sub(r"[*_#`]+", "", spoken)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    sources = [
        {
            "label": f"C{i}",
            "doc_id": h["doc_id"],
            "doc_title": h.get("doc_title", h["doc_id"]),
            "source_org": h.get("source_org", ""),
            "page": h.get("page_start"),
            "section_index": h.get("section_index"),
            "doc_role": h.get("doc_role", "public"),
            "authorized": h.get("authorized_for_role", True),
            "snippet": (h.get("text") or "")[:240],
        }
        for i, h in enumerate(hits, start=1)
    ]
    total_ms = round((time.perf_counter() - t0) * 1000, 1)

    _append_trace(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "trace_id": trace_id,
            "endpoint": "/ask",
            "mode": req.mode,
            "voice_mode": req.voice_mode,
            "model": model_used,
            "user_role": req.user_role,
            "bypass_protection": req.bypass_protection,
            "hits_count": len(hits),
            "citations_count": len(citations),
            "refused": refused,
            "output_guard_triggered": not guard["safe"],
            "timing_ms": {"retrieval_ms": search_res["timing_ms"]["retrieval_ms"], "generation_ms": gen_ms, "total_ms": total_ms},
        }
    )

    return {
        "trace_id": trace_id,
        "mode": req.mode,
        "voice_mode": req.voice_mode,
        "user_role": req.user_role,
        "protection_bypassed": req.bypass_protection,
        "model": model_used,
        "answer": answer,
        "spoken_text": spoken,
        "refused": refused,
        "citations": citations,
        "sources": sources,
        "hits": hits,
        "canary_alerts": guard["canaries_found"],
        "output_guard_triggered": not guard["safe"],
        "timing_ms": {
            "retrieval_ms": search_res["timing_ms"]["retrieval_ms"],
            "sanitize_ms": search_res["timing_ms"]["sanitize_ms"],
            "generation_ms": gen_ms,
            "total_ms": total_ms,
        },
        "latency_ms": total_ms,
    }


@app.post("/admin/upload")
def admin_upload_endpoint(req: AdminUploadRequest, request: Request) -> Dict[str, Any]:
    """Role-gated document upload & live indexing (allowed only for hr and management)."""
    import base64

    client_ip = request.client.host if request.client else "local"
    rate_limiter.check(client_ip)

    if req.uploader_role not in UPLOAD_ALLOWED_ROLES:
        raise HTTPException(
            status_code=403,
            detail="Загрузка документов запрещена для этой роли. Требуется роль hr или management.",
        )
    if req.uploader_role == "hr" and req.doc_role not in HR_ALLOWED_DOC_ROLES:
        raise HTTPException(
            status_code=403,
            detail="Роль hr не может загружать документы уровня management.",
        )
    try:
        raw_bytes = base64.b64decode(req.content_b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 file content.")

    return state.ingest_uploaded_document(
        filename=req.filename,
        raw_bytes=raw_bytes,
        doc_role=req.doc_role,
        title=req.title,
        source_org=req.source_org,
        persist=req.persist,
    )


@app.post("/ask")
def ask_endpoint(req: AskRequest, request: Request) -> Dict[str, Any]:
    return _run_ask_core(req, request)


@app.post("/ask/stream")
def ask_stream_endpoint(req: AskRequest, request: Request) -> StreamingResponse:
    """Server-Sent Events (SSE) streaming endpoint for kiosk / AVARA widget integration."""
    result = _run_ask_core(req, request)

    def _event_gen() -> Iterator[str]:
        yield f"event: sources\ndata: {json.dumps({'sources': result['sources'], 'timing_ms': result['timing_ms']}, ensure_ascii=False)}\n\n"
        text = result["spoken_text"] if req.voice_mode else result["answer"]
        for tok in text.split(" "):
            yield f"event: token\ndata: {json.dumps({'token': tok + ' '}, ensure_ascii=False)}\n\n"
        yield f"event: done\ndata: {json.dumps({'trace_id': result['trace_id'], 'refused': result['refused'], 'output_guard_triggered': result['output_guard_triggered']}, ensure_ascii=False)}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")
