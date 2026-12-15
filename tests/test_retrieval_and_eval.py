"""Unit tests for rag_lab.retrieval, rag_lab.eval, and secret hygiene (Part C5)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import List

import numpy as np

from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import evaluate_single_question
from rag_lab.retrieval.dense_index import DenseIndex, format_e5_passage, format_e5_query
from rag_lab.retrieval.hybrid import fuse_rrf
from rag_lab.retrieval.tokenize import tokenize_text


def test_tokenize_mixed_ru_en():
    """Snowball stemming handles mixed Cyrillic (Russian) and Latin (English) tokens."""
    text = "Корпоративное управление и policies для сотрудников organizations 2026"
    plain = tokenize_text(text, mode="plain")
    stem = tokenize_text(text, mode="stem")

    assert "и" not in plain and "для" not in plain  # stopwords removed
    assert "2026" in plain
    assert len(stem) == len(plain)
    # Russian & English inflectional endings stemmed
    assert stem[0] != plain[0]  # корпоративное -> корпоративн
    assert "polic" in stem[2]   # policies -> polici
    assert "organ" in stem[4]   # organizations -> organ


def test_rrf_toy_example_known_answer():
    """RRF with k=60 produces exact expected rank order and scores."""
    bm25 = [(0, 10.0), (1, 8.0), (2, 5.0)]
    dense = [(2, 0.95), (0, 0.80), (3, 0.70)]
    fused = fuse_rrf(bm25, dense, k=60, top_k=4)

    score_map = {idx: sc for idx, sc, _ in fused}
    # idx=0: rank1 in bm25 + rank2 in dense => 1/61 + 1/62
    assert math.isclose(score_map[0], 1 / 61 + 1 / 62, rel_tol=1e-6)
    # idx=2: rank3 in bm25 + rank1 in dense => 1/63 + 1/61
    assert math.isclose(score_map[2], 1 / 63 + 1 / 61, rel_tol=1e-6)
    assert fused[0][0] == 0
    assert fused[1][0] == 2


def test_recall_mrr_ndcg_toy_data():
    """Verify exact Recall@k, MRR@10, and nDCG@10 on toy retrieved list."""
    chunks = {
        "c1": {"chunk_id": "c1", "doc_id": "d1", "page_start": 1, "page_end": 1, "text": "irrelevant text"},
        "c2": {"chunk_id": "c2", "doc_id": "d1", "page_start": 2, "page_end": 2, "text": "the board meets quarterly every year"},
        "c3": {"chunk_id": "c3", "doc_id": "d2", "page_start": 1, "page_end": 1, "text": "other doc text"},
    }
    question = {
        "q_id": "q1",
        "answerable": True,
        "language": "en",
        "question_type": "factoid",
        "evidence": [{"doc_id": "d1", "page": 2, "quote": "board meets quarterly"}],
    }
    hits = [
        {"chunk_id": "c1", "doc_id": "d1", "rank": 1, "score": 0.9},
        {"chunk_id": "c2", "doc_id": "d1", "rank": 2, "score": 0.8},
        {"chunk_id": "c3", "doc_id": "d2", "rank": 3, "score": 0.5},
    ]
    m = evaluate_single_question(question, hits, chunks)
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == 1.0
    assert m["mrr@10"] == 0.5
    assert math.isclose(m["ndcg@10"], 1.0 / math.log2(3), rel_tol=1e-6)


def test_evidence_matching_substring_overlap_and_page_tolerance():
    """Match by substring, >=80% word overlap, and +-1 page tolerance."""
    ch = {
        "doc_id": "docA",
        "page_start": 5,
        "page_end": 5,
        "text": "Совет директоров утверждает антикоррупционную политику компании ежегодно.",
    }
    # Exact substring on same page
    assert chunk_matches_evidence(ch, {"doc_id": "docA", "page": 5, "quote": "утверждает антикоррупционную политику"})
    # +-1 page tolerance allowed
    assert chunk_matches_evidence(ch, {"doc_id": "docA", "page": 6, "quote": "утверждает антикоррупционную политику"})
    # +-2 pages rejected
    assert not chunk_matches_evidence(ch, {"doc_id": "docA", "page": 7, "quote": "утверждает антикоррупционную политику"})
    # >=80% word overlap (4 of 5 words match)
    assert chunk_matches_evidence(ch, {"doc_id": "docA", "page": 5, "quote": "Совет директоров утверждает политику организации"})
    # Wrong doc_id rejected
    assert not chunk_matches_evidence(ch, {"doc_id": "docB", "page": 5, "quote": "утверждает антикоррупционную политику"})


def test_e5_prefixes():
    assert format_e5_query("what is the policy?", "intfloat/multilingual-e5-small") == "query: what is the policy?"
    assert format_e5_passage("The policy states...", "intfloat/multilingual-e5-small") == "passage: The policy states..."


def test_dense_embedding_cache_reuse(tmp_path: Path):
    """DenseIndex computes embeddings once and reuses disk cache on second init."""

    class CountingFakeEncoder:
        def __init__(self):
            self.calls = 0

        def encode(self, texts: List[str], **kwargs):
            self.calls += 1
            rng = np.random.default_rng(123)
            arr = rng.random((len(texts), 8), dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
            return arr / norms

    chunks = [
        {"chunk_id": "c0", "doc_id": "d1", "text": "First chunk text"},
        {"chunk_id": "c1", "doc_id": "d1", "text": "Second chunk text"},
    ]
    enc = CountingFakeEncoder()
    idx1 = DenseIndex(chunks, run_id="test_run", index_root=tmp_path, encoder=enc)
    assert idx1.cache_hit is False
    assert enc.calls == 1

    idx2 = DenseIndex(chunks, run_id="test_run", index_root=tmp_path, encoder=enc)
    assert idx2.cache_hit is True
    assert enc.calls == 1  # No re-encoding!


def test_no_api_key_in_secrets_or_configs():
    """Verify no sk-... OpenAI key string exists in rag_lab/secrets.py, configs/, or scripts/."""
    root = Path(__file__).resolve().parent.parent
    key_pattern = re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}")
    scan_paths = (
        [root / "rag_lab" / "secrets.py"]
        + list((root / "configs").rglob("*.yaml"))
        + list((root / "scripts").rglob("*.py"))
    )
    for p in scan_paths:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not key_pattern.search(txt), f"Potential API key leaked in {p}"


def test_prepend_doc_title_used_by_indexes_not_evidence_matching(tmp_path: Path):
    """BM25 & Dense index `index_text` when present, while evidence matching uses `text`."""
    from rag_lab.retrieval.bm25_index import BM25Index

    orig_text = "Обучающийся формирует индивидуальный учебный план самостоятельно с помощью эдвайзера."
    idx_txt = "Документ: Академическая политика | Организация: Astana IT University | Раздел: Учебный процесс\n" + orig_text

    # BM25 finds the chunk by an organization term that ONLY appears in index_text
    chunks = [
        {"chunk_id": "c0", "doc_id": "aitu_ap", "text": orig_text, "index_text": idx_txt},
        {"chunk_id": "c1", "doc_id": "other", "text": "Совсем другой документ без упоминаний.", "index_text": "Документ: Другой\nСовсем другой документ без упоминаний."},
    ]
    bm = BM25Index(chunks, tokenization="stem")
    hits, _ = bm.search("Astana University политика", top_k=2)
    assert hits[0][0] == 0

    # DenseIndex encodes index_text (not only text)
    seen_passages: List[str] = []

    class CaptureEncoder:
        def encode(self, texts: List[str], **kwargs):
            seen_passages.extend(texts)
            arr = np.ones((len(texts), 4), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    DenseIndex(chunks, run_id="prepend_test", index_root=tmp_path, encoder=CaptureEncoder())
    assert any("Astana IT University" in p for p in seen_passages)

    # Evidence matching still checks chunk["text"], NOT index_text
    assert chunk_matches_evidence(chunks[0], {"doc_id": "aitu_ap", "quote": "индивидуальный учебный план"}) is True
    assert chunk_matches_evidence(chunks[0], {"doc_id": "aitu_ap", "quote": "Astana IT University"}) is False


def test_missing_doc_id_guard_raises():
    """assert_all_goldset_docs_present raises ValueError if any goldset doc_id is absent."""
    import pytest
    from rag_lab.eval.evaluate import assert_all_goldset_docs_present

    questions = [{"q_id": "q1", "evidence": [{"doc_id": "missing_doc", "quote": "abc"}]}]
    chunks = [{"chunk_id": "c0", "doc_id": "present_doc", "text": "abc"}]
    with pytest.raises(ValueError, match="missing_doc"):
        assert_all_goldset_docs_present(questions, chunks, ingest_run_id="test_ingest")
