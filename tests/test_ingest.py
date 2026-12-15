"""Unit tests for rag_lab.ingest (Part 7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from docx import Document

from rag_lab.ingest.chunkers import TokenCounter, chunk_blocks, split_table_to_chunks
from rag_lab.ingest.cleaning import clean_blocks, normalize_template_line
from rag_lab.ingest.parsers import parse_docx_text


class WhitespaceTokenCounter(TokenCounter):
    def encode(self, text: str) -> List[int]:
        return list(range(len(text.split())))

    def decode(self, ids: List[int]) -> str:
        return " ".join(f"w{i}" for i in ids)

    def count(self, text: str) -> int:
        return len(text.split())


class WordKeepingCounter(TokenCounter):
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


def test_unified_cleaning_identical_across_three_parsers():
    """(a) Same page_remove_map removes repeating header identically across all 3 parser styles."""
    header_norm = normalize_template_line("ACME Policy — Page 1 of 5")
    remove_map = {p: {header_norm} for p in range(1, 6)}

    # Simulate outputs from pymupdf_text (plain), pymupdf4llm_md (### heading), docling_md (**bold**)
    parser_outputs = {
        "pymupdf_text": [
            {"doc_id": "d", "page": p, "text": f"ACME Policy — Page {p} of 5", "block_type": "paragraph", "heading_path": []}
            for p in range(1, 6)
        ] + [
            {"doc_id": "d", "page": p, "text": f"Body paragraph {p}.", "block_type": "paragraph", "heading_path": []}
            for p in range(1, 6)
        ],
        "pymupdf4llm_md": [
            {"doc_id": "d", "page": p, "text": f"### ACME Policy — Page {p} of 5", "block_type": "heading", "heading_path": ["ACME"]}
            for p in range(1, 6)
        ] + [
            {"doc_id": "d", "page": p, "text": f"Body paragraph {p}.", "block_type": "paragraph", "heading_path": ["ACME"]}
            for p in range(1, 6)
        ],
        "docling_md": [
            {"doc_id": "d", "page": p, "text": f"**ACME Policy — Page {p} of 5**", "block_type": "paragraph", "heading_path": []}
            for p in range(1, 6)
        ] + [
            {"doc_id": "d", "page": p, "text": f"Body paragraph {p}.", "block_type": "paragraph", "heading_path": []}
            for p in range(1, 6)
        ],
    }

    cleaned_texts = {}
    for pname, blocks in parser_outputs.items():
        cleaned, stats = clean_blocks(blocks, page_remove_map=remove_map)
        joined = "\n".join(b["text"] for b in cleaned)
        assert "ACME Policy" not in joined, f"Header leaked in {pname}"
        assert stats["remove_headers_footers"] > 0
        cleaned_texts[pname] = joined

    # All three parsers produce identical cleaned body text
    assert cleaned_texts["pymupdf_text"] == cleaned_texts["pymupdf4llm_md"] == cleaned_texts["docling_md"]


def test_short_heading_attaches_to_next_block():
    """(b) A heading shorter than 20 tokens attaches to the following block instead of a tiny chunk."""
    counter = WordKeepingCounter()
    blocks = [
        {"doc_id": "d", "page": 1, "text": "## Chapter 1", "block_type": "heading", "heading_path": ["Chapter 1"]},
        {
            "doc_id": "d",
            "page": 1,
            "text": " ".join(f"content{i}" for i in range(35)),
            "block_type": "paragraph",
            "heading_path": ["Chapter 1"],
        },
        {"doc_id": "d", "page": 2, "text": "## Chapter 2", "block_type": "heading", "heading_path": ["Chapter 2"]},
        {
            "doc_id": "d",
            "page": 2,
            "text": " ".join(f"second{i}" for i in range(35)),
            "block_type": "paragraph",
            "heading_path": ["Chapter 2"],
        },
    ]

    chunks = chunk_blocks(
        blocks,
        doc_id="d",
        chunker_cfg={"type": "recursive", "chunk_size": 100, "chunk_overlap": 10},
        counter=counter,
    )
    assert len(chunks) == 2
    assert chunks[0]["text"].startswith("## Chapter 1")
    assert "content0" in chunks[0]["text"]
    assert chunks[1]["text"].startswith("## Chapter 2")
    assert "second0" in chunks[1]["text"]
    assert all(ch["n_tokens"] >= 20 for ch in chunks)


def test_docx_merged_cell_table_unrolled(tmp_path: Path):
    """(c) DOCX table with vertically merged cells repeats the merged value in rows."""
    doc = Document()
    doc.add_heading("Section One", level=1)
    doc.add_paragraph("Introductory paragraph for section one.")

    tbl = doc.add_table(rows=4, cols=3)
    tbl.cell(0, 0).text = "Category"
    tbl.cell(0, 1).text = "Metric"
    tbl.cell(0, 2).text = "Value"

    tbl.cell(1, 0).text = "Governance"
    tbl.cell(1, 1).text = "Audit"
    tbl.cell(1, 2).text = "100%"

    # Vertically merge (1, 0) and (2, 0)
    tbl.cell(1, 0).merge(tbl.cell(2, 0))
    tbl.cell(2, 1).text = "Risk"
    tbl.cell(2, 2).text = "95%"

    tbl.cell(3, 0).text = "Compliance"
    tbl.cell(3, 1).text = "Training"
    tbl.cell(3, 2).text = "98%"

    docx_path = tmp_path / "merged_test.docx"
    doc.save(str(docx_path))

    blocks = parse_docx_text(docx_path, doc_id="merged_test")
    tbl_blocks = [b for b in blocks if b["block_type"] == "table"]
    assert len(tbl_blocks) == 1
    assert tbl_blocks[0]["page"] is None
    assert tbl_blocks[0]["heading_path"] == ["Section One"]

    lines = tbl_blocks[0]["text"].splitlines()
    # Row 2 (index 3 in markdown: header, sep, row1, row2) must repeat "Governance"
    assert "| Governance | Audit | 100% |" in lines[2]
    assert "| Governance | Risk | 95% |" in lines[3]
    assert "| Compliance | Training | 98% |" in lines[4]


def test_table_never_split_mid_row():
    counter = WhitespaceTokenCounter()
    header = "| ColA | ColB |\n| --- | --- |"
    rows = [f"| Row{i}ValA | Row{i}ValB |" for i in range(1, 15)]
    table_md = "\n".join([header] + rows)

    parts = split_table_to_chunks(table_md, max_tokens=25, counter=counter)
    assert len(parts) > 1
    for part in parts:
        lines = part.splitlines()
        assert lines[0] == "| ColA | ColB |"
        assert lines[1] == "| --- | --- |"


def test_chunks_jsonl_schema_allows_null_pages():
    """(d) Schema validates both PDF (int pages) and DOCX (page_start=None, page_end=None)."""
    required_fields = {
        "chunk_id",
        "doc_id",
        "parent_id",
        "page_start",
        "page_end",
        "section_index",
        "paragraph_range",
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

    docx_record = {
        "chunk_id": "docx_doc__c0000",
        "doc_id": "docx_doc",
        "parent_id": None,
        "page_start": None,
        "page_end": None,
        "section_index": 1,
        "paragraph_range": [0, 3],
        "heading_path": ["Section One"],
        "language": "ru",
        "text": "Sample DOCX chunk text",
        "n_tokens": 4,
        "block_type": "paragraph",
        "parser": "docx_text",
        "chunker": "recursive_400_60",
        "cleaning_flags": {"enabled": True},
        "access_role_sim": None,
        "doc_version_note": "2024",
    }
    assert required_fields.issubset(docx_record.keys())
    assert docx_record["page_start"] is None and docx_record["page_end"] is None
    assert docx_record["section_index"] == 1
    assert docx_record["paragraph_range"] == [0, 3]

    # Also validate any generated grid runs in data/chunks/grid_*
    chunks_root = Path(__file__).resolve().parent.parent / "data" / "chunks"
    if chunks_root.exists():
        for jsonl_file in chunks_root.glob("grid_*/chunks.jsonl"):
            with jsonl_file.open("r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            assert len(lines) > 0
            for ln in lines[:50]:
                rec = json.loads(ln)
                assert required_fields.issubset(rec.keys()), f"Missing keys in {jsonl_file}"
                assert rec["page_start"] is None or (isinstance(rec["page_start"], int) and rec["page_start"] >= 1)
                assert rec["page_end"] is None or (isinstance(rec["page_end"], int) and rec["page_end"] >= rec["page_start"])
