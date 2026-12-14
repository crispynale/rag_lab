"""Fast unit tests for rag_lab.ingest (cleaning, chunkers, table safety, schema)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from rag_lab.ingest.chunkers import TokenCounter, chunk_blocks, split_table_to_chunks
from rag_lab.ingest.cleaning import clean_blocks


class WhitespaceTokenCounter(TokenCounter):
    """Deterministic offline tokenizer for fast unit tests (1 word = 1 token)."""

    def encode(self, text: str) -> List[int]:
        return list(range(len(text.split())))

    def decode(self, ids: List[int]) -> str:
        return " ".join(f"w{i}" for i in ids)

    def count(self, text: str) -> int:
        return len(text.split())


class WordKeepingCounter(TokenCounter):
    """Preserves real words in encode/decode for fixed-window tests."""

    def __init__(self):
        super().__init__(tokenizer=None)
        self._vocab: List[str] = []

    def encode(self, text: str) -> List[int]:
        words = text.split()
        ids = []
        for w in words:
            self._vocab.append(w)
            ids.append(len(self._vocab) - 1)
        return ids

    def decode(self, ids: List[int]) -> str:
        return " ".join(self._vocab[i] for i in ids)

    def count(self, text: str) -> int:
        return len(text.split())


def test_header_footer_cleaning_synthetic():
    """Repeating headers/footers in top/bottom 8% on >=40% of pages must be removed."""
    blocks = []
    for p in range(1, 6):
        # Top 8% repeating header
        blocks.append(
            {
                "doc_id": "synth",
                "page": p,
                "text": f"ACME Corp Policy — Page {p} of 5",
                "block_type": "paragraph",
                "heading_path": [],
                "bbox": (50.0, 20.0, 500.0, 50.0),
                "page_height": 842.0,
            }
        )
        # Main body text (middle of page)
        blocks.append(
            {
                "doc_id": "synth",
                "page": p,
                "text": f"\uf0b7 Section {p}: impor-\ntant policy content for page {p}.",
                "block_type": "paragraph",
                "heading_path": [],
                "bbox": (50.0, 200.0, 500.0, 500.0),
                "page_height": 842.0,
            }
        )
        # Bottom 8% page number
        blocks.append(
            {
                "doc_id": "synth",
                "page": p,
                "text": str(p),
                "block_type": "paragraph",
                "heading_path": [],
                "bbox": (280.0, 800.0, 310.0, 830.0),
                "page_height": 842.0,
            }
        )

    cleaned, stats = clean_blocks(blocks)
    joined = "\n".join(b["text"] for b in cleaned)

    assert "ACME Corp Policy" not in joined
    assert stats["remove_headers_footers"] > 0
    assert "important policy content" in joined  # hyphenation fixed
    assert "- Section 1:" in joined  # PUA bullet replaced with "- "
    assert "\uf0b7" not in joined


def test_chunker_respects_token_limit():
    """Neither fixed nor recursive nor parent_child child chunks may exceed max_tokens."""
    counter = WordKeepingCounter()
    long_para = " ".join(f"word{i}" for i in range(250))
    blocks = [
        {"doc_id": "d1", "page": 1, "text": "# Title", "block_type": "heading", "heading_path": ["Title"]},
        {"doc_id": "d1", "page": 1, "text": long_para, "block_type": "paragraph", "heading_path": ["Title"]},
        {"doc_id": "d1", "page": 2, "text": long_para, "block_type": "paragraph", "heading_path": ["Title"]},
    ]

    for ctype in ("fixed", "recursive"):
        chunks = chunk_blocks(
            blocks,
            doc_id="d1",
            chunker_cfg={"type": ctype, "chunk_size": 80, "chunk_overlap": 15},
            counter=counter,
        )
        assert len(chunks) >= 5
        for ch in chunks:
            assert ch["n_tokens"] <= 80, f"{ctype} exceeded limit: {ch['n_tokens']}"

    pc_chunks = chunk_blocks(
        blocks,
        doc_id="d1",
        chunker_cfg={"type": "parent_child", "parent_size": 120, "parent_overlap": 20, "child_size": 40, "child_overlap": 5},
        counter=counter,
    )
    parents = [c for c in pc_chunks if c["parent_id"] is None]
    children = [c for c in pc_chunks if c["parent_id"] is not None]
    assert len(parents) >= 3
    assert len(children) >= len(parents)
    parent_ids = {p["chunk_id"] for p in parents}
    for ch in children:
        assert ch["parent_id"] in parent_ids
        assert ch["n_tokens"] <= 40


def test_table_never_split_mid_row():
    """Tables stay whole if <= limit, or split by rows with header repeated."""
    counter = WhitespaceTokenCounter()
    header = "| ColA | ColB |\n| --- | --- |"
    rows = [f"| Row{i}ValA | Row{i}ValB |" for i in range(1, 15)]
    table_md = "\n".join([header] + rows)

    # Small limit forces row-wise split
    parts = split_table_to_chunks(table_md, max_tokens=25, counter=counter)
    assert len(parts) > 1
    for part in parts:
        lines = part.splitlines()
        assert lines[0] == "| ColA | ColB |"
        assert lines[1] == "| --- | --- |"
        for ln in lines:
            assert ln.startswith("|") and ln.endswith("|")

    # Large limit keeps table in a single chunk
    whole = split_table_to_chunks(table_md, max_tokens=500, counter=counter)
    assert len(whole) == 1
    assert whole[0] == table_md


def test_chunks_jsonl_schema():
    """Validate required fields on chunks.jsonl records if any run exists, plus synthetic record."""
    required_fields = {
        "chunk_id",
        "doc_id",
        "parent_id",
        "page_start",
        "page_end",
        "heading_path",
        "language",
        "text",
        "n_tokens",
        "block_type",
        "parser",
        "chunker",
        "cleaning_flags",
        "access_role_sim",
        "doc_version_note",
    }

    sample_record = {
        "chunk_id": "doc__c0000",
        "doc_id": "doc",
        "parent_id": None,
        "page_start": 1,
        "page_end": 1,
        "heading_path": [],
        "language": "en",
        "text": "Sample chunk text",
        "n_tokens": 3,
        "block_type": "paragraph",
        "parser": "pymupdf_text",
        "chunker": "fixed_400_60",
        "cleaning_flags": {"enabled": True},
        "access_role_sim": None,
        "doc_version_note": None,
    }
    assert required_fields.issubset(sample_record.keys())

    # If real ingest runs exist in data/chunks/, validate their actual JSONL files too
    chunks_root = Path(__file__).resolve().parent.parent / "data" / "chunks"
    if chunks_root.exists():
        for jsonl_file in chunks_root.glob("*/chunks.jsonl"):
            with jsonl_file.open("r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            assert len(lines) > 0, f"Empty {jsonl_file}"
            for ln in lines[:50]:
                rec = json.loads(ln)
                assert required_fields.issubset(rec.keys()), f"Missing keys in {jsonl_file}"
                assert isinstance(rec["heading_path"], list)
                assert isinstance(rec["n_tokens"], int) and rec["n_tokens"] > 0
                assert isinstance(rec["page_start"], int) and rec["page_start"] >= 1
                assert isinstance(rec["page_end"], int) and rec["page_end"] >= rec["page_start"]
