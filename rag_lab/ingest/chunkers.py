"""Token-aware chunkers using intfloat/multilingual-e5-small tokenizer.

Supports:
  - fixed: N-token sliding window with M-token overlap (default 400/60)
  - recursive: respects heading_path and paragraphs up to N tokens with M overlap
  - parent_child: parent chunks (~600 tokens) + child chunks (~150 tokens) linked by parent_id

Table integrity:
  Tables are never cut mid-row. If a table fits within max_tokens, it is kept
  whole in one chunk; otherwise it is split by rows with the Markdown table
  header + separator repeated at the top of every chunk.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

TOKENIZER_NAME = "intfloat/multilingual-e5-small"


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    # Suppress max-length warning when tokenizing long documents before splitting
    tok.model_max_length = 10_000_000
    return tok


class TokenCounter:
    """Wrapper around HF multilingual-e5-small tokenizer (swappable for fast tests)."""

    def __init__(self, tokenizer=None):
        self._tok = tokenizer

    @property
    def tok(self):
        if self._tok is None:
            self._tok = get_tokenizer()
        return self._tok

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: List[int]) -> str:
        if not ids:
            return ""
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    def count(self, text: str) -> int:
        return len(self.encode(text))


def split_table_to_chunks(
    table_text: str,
    max_tokens: int,
    counter: TokenCounter,
) -> List[str]:
    """Keep table intact if <= max_tokens, else split by rows repeating header."""
    table_text = table_text.strip()
    if not table_text:
        return []
    if counter.count(table_text) <= max_tokens:
        return [table_text]

    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_text]

    # Detect Markdown header + separator
    has_md_sep = bool(re.match(r"^\s*\|[\s:\-\|]+\|\s*$", lines[1]))
    if has_md_sep:
        header_lines = lines[:2]
        body_lines = lines[2:]
    else:
        header_lines = lines[:1]
        body_lines = lines[1:]

    header_block = "\n".join(header_lines)
    chunks: List[str] = []
    cur_rows: List[str] = []

    for row in body_lines:
        candidate = "\n".join([header_block] + cur_rows + [row])
        if counter.count(candidate) <= max_tokens or not cur_rows:
            cur_rows.append(row)
        else:
            chunks.append("\n".join([header_block] + cur_rows))
            cur_rows = [row]

    if cur_rows:
        chunks.append("\n".join([header_block] + cur_rows))
    return chunks


def _split_long_text_fixed(
    text: str,
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
) -> List[str]:
    ids = counter.encode(text)
    if not ids:
        return []
    if len(ids) <= max_tokens:
        return [text.strip()]
    step = max(1, max_tokens - min(overlap, max_tokens - 1))
    out: List[str] = []
    for start in range(0, len(ids), step):
        window = ids[start : start + max_tokens]
        decoded = counter.decode(window)
        if decoded:
            out.append(decoded)
        if start + max_tokens >= len(ids):
            break
    return out


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _tail_overlap_text(text: str, overlap: int, counter: TokenCounter) -> str:
    if overlap <= 0 or not text:
        return ""
    ids = counter.encode(text)
    if len(ids) <= overlap:
        return text
    return counter.decode(ids[-overlap:])


def _chunk_fixed(
    blocks: List[Dict[str, Any]],
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
) -> List[Dict[str, Any]]:
    """Fixed token window over non-table blocks; tables stay intact or split by rows."""
    chunks: List[Dict[str, Any]] = []
    text_buf: List[Tuple[int, str, List[str]]] = []  # (page, text, heading_path)

    def flush_text_buf() -> None:
        if not text_buf:
            return
        # Map each token span back to page numbers
        token_ids: List[int] = []
        token_pages: List[int] = []
        first_heading = text_buf[0][2]

        for idx, (page, txt, _) in enumerate(text_buf):
            piece = txt if idx == 0 else "\n\n" + txt
            ids = counter.encode(piece)
            token_ids.extend(ids)
            token_pages.extend([page] * len(ids))

        text_buf.clear()
        if not token_ids:
            return

        step = max(1, max_tokens - min(overlap, max_tokens - 1))
        for start in range(0, len(token_ids), step):
            end = min(len(token_ids), start + max_tokens)
            win_ids = token_ids[start:end]
            win_pages = token_pages[start:end]
            decoded = counter.decode(win_ids)
            if decoded:
                chunks.append(
                    {
                        "text": decoded,
                        "n_tokens": counter.count(decoded),
                        "page_start": min(win_pages),
                        "page_end": max(win_pages),
                        "heading_path": first_heading,
                        "block_type": "paragraph",
                    }
                )
            if end >= len(token_ids):
                break

    for b in blocks:
        btype = b.get("block_type", "paragraph")
        txt = (b.get("text") or "").strip()
        if not txt:
            continue
        page = int(b.get("page", 1))
        hpath = list(b.get("heading_path") or [])

        if btype == "table":
            flush_text_buf()
            for tchunk in split_table_to_chunks(txt, max_tokens, counter):
                chunks.append(
                    {
                        "text": tchunk,
                        "n_tokens": counter.count(tchunk),
                        "page_start": page,
                        "page_end": page,
                        "heading_path": hpath,
                        "block_type": "table",
                    }
                )
        else:
            text_buf.append((page, txt, hpath))

    flush_text_buf()
    return chunks


def _chunk_recursive(
    blocks: List[Dict[str, Any]],
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
) -> List[Dict[str, Any]]:
    """Structure-aware chunker: respects heading_path, paragraphs, and table boundaries."""
    chunks: List[Dict[str, Any]] = []
    cur_parts: List[str] = []
    cur_pages: List[int] = []
    cur_heading: List[str] = []

    def emit_current(carry_overlap: bool = False) -> None:
        nonlocal cur_parts, cur_pages
        if not cur_parts:
            return
        joined = "\n\n".join(cur_parts).strip()
        if joined:
            n_tok = counter.count(joined)
            chunks.append(
                {
                    "text": joined,
                    "n_tokens": n_tok,
                    "page_start": min(cur_pages),
                    "page_end": max(cur_pages),
                    "heading_path": list(cur_heading),
                    "block_type": "paragraph",
                }
            )
            if carry_overlap and overlap > 0:
                ov = _tail_overlap_text(joined, overlap, counter)
                last_p = cur_pages[-1]
                cur_parts = [ov] if ov else []
                cur_pages = [last_p] if ov else []
                return
        cur_parts = []
        cur_pages = []

    def add_unit(unit_text: str, page: int, hpath: List[str]) -> None:
        nonlocal cur_heading
        if hpath != cur_heading and cur_parts:
            emit_current(carry_overlap=False)
        cur_heading = list(hpath)

        candidate = "\n\n".join(cur_parts + [unit_text]).strip()
        if counter.count(candidate) <= max_tokens:
            cur_parts.append(unit_text)
            cur_pages.append(page)
            return

        if cur_parts:
            emit_current(carry_overlap=True)
            candidate_after = "\n\n".join(cur_parts + [unit_text]).strip()
            if counter.count(candidate_after) <= max_tokens:
                cur_parts.append(unit_text)
                cur_pages.append(page)
                return
            # Overlap + unit still exceeds max_tokens: drop overlap and try unit alone
            cur_parts.clear()
            cur_pages.clear()

        if counter.count(unit_text) <= max_tokens:
            cur_parts.append(unit_text)
            cur_pages.append(page)
            return

        # Unit itself exceeds max_tokens: split by sentences, then fixed tokens
        for sent in _split_sentences(unit_text):
            if counter.count(sent) <= max_tokens:
                cand_s = "\n\n".join(cur_parts + [sent]).strip()
                if counter.count(cand_s) <= max_tokens:
                    cur_parts.append(sent)
                    cur_pages.append(page)
                else:
                    emit_current(carry_overlap=True)
                    if counter.count("\n\n".join(cur_parts + [sent]).strip()) > max_tokens:
                        cur_parts.clear()
                        cur_pages.clear()
                    cur_parts.append(sent)
                    cur_pages.append(page)
            else:
                emit_current(carry_overlap=False)
                for sub in _split_long_text_fixed(sent, max_tokens, overlap, counter):
                    chunks.append(
                        {
                            "text": sub,
                            "n_tokens": counter.count(sub),
                            "page_start": page,
                            "page_end": page,
                            "heading_path": list(hpath),
                            "block_type": "paragraph",
                        }
                    )

    for b in blocks:
        btype = b.get("block_type", "paragraph")
        txt = (b.get("text") or "").strip()
        if not txt:
            continue
        page = int(b.get("page", 1))
        hpath = list(b.get("heading_path") or [])

        if btype == "table":
            emit_current(carry_overlap=False)
            for tchunk in split_table_to_chunks(txt, max_tokens, counter):
                chunks.append(
                    {
                        "text": tchunk,
                        "n_tokens": counter.count(tchunk),
                        "page_start": page,
                        "page_end": page,
                        "heading_path": hpath,
                        "block_type": "table",
                    }
                )
        elif btype == "heading":
            emit_current(carry_overlap=False)
            cur_heading = list(hpath)
            cur_parts.append(txt)
            cur_pages.append(page)
        else:
            add_unit(txt, page, hpath)

    emit_current(carry_overlap=False)
    return chunks


def _chunk_parent_child(
    blocks: List[Dict[str, Any]],
    doc_id: str,
    parent_tokens: int,
    parent_overlap: int,
    child_tokens: int,
    child_overlap: int,
    counter: TokenCounter,
) -> List[Dict[str, Any]]:
    """Build parent chunks (~600 tokens) and child chunks (~150 tokens) linked by parent_id."""
    parents = _chunk_recursive(blocks, parent_tokens, parent_overlap, counter)
    output: List[Dict[str, Any]] = []

    for p_idx, parent in enumerate(parents):
        parent_id = f"{doc_id}__p{p_idx:04d}"
        parent_entry = dict(parent)
        parent_entry["chunk_id"] = parent_id
        parent_entry["parent_id"] = None
        output.append(parent_entry)

        if parent["block_type"] == "table":
            child_texts = split_table_to_chunks(parent["text"], child_tokens, counter)
        else:
            child_blocks = [
                {
                    "page": parent["page_start"],
                    "text": parent["text"],
                    "block_type": "paragraph",
                    "heading_path": parent["heading_path"],
                }
            ]
            child_objs = _chunk_recursive(child_blocks, child_tokens, child_overlap, counter)
            child_texts = [c["text"] for c in child_objs]

        for c_idx, ctext in enumerate(child_texts):
            output.append(
                {
                    "chunk_id": f"{parent_id}__c{c_idx:03d}",
                    "parent_id": parent_id,
                    "text": ctext,
                    "n_tokens": counter.count(ctext),
                    "page_start": parent["page_start"],
                    "page_end": parent["page_end"],
                    "heading_path": parent["heading_path"],
                    "block_type": parent["block_type"],
                }
            )

    return output


def chunk_blocks(
    blocks: List[Dict[str, Any]],
    doc_id: str,
    chunker_cfg: Dict[str, Any],
    counter: Optional[TokenCounter] = None,
) -> List[Dict[str, Any]]:
    """Chunk cleaned document blocks according to chunker_cfg."""
    tc = counter or TokenCounter()
    ctype = (chunker_cfg.get("type") or "fixed").strip().lower()

    if ctype == "fixed":
        max_tokens = int(chunker_cfg.get("chunk_size", 400))
        overlap = int(chunker_cfg.get("chunk_overlap", 60))
        raw = _chunk_fixed(blocks, max_tokens, overlap, tc)
        for i, item in enumerate(raw):
            item["chunk_id"] = f"{doc_id}__c{i:04d}"
            item["parent_id"] = None
        return raw

    if ctype == "recursive":
        max_tokens = int(chunker_cfg.get("chunk_size", 400))
        overlap = int(chunker_cfg.get("chunk_overlap", 60))
        raw = _chunk_recursive(blocks, max_tokens, overlap, tc)
        for i, item in enumerate(raw):
            item["chunk_id"] = f"{doc_id}__c{i:04d}"
            item["parent_id"] = None
        return raw

    if ctype == "parent_child":
        parent_tokens = int(chunker_cfg.get("parent_size", 600))
        parent_overlap = int(chunker_cfg.get("parent_overlap", 80))
        child_tokens = int(chunker_cfg.get("child_size", 150))
        child_overlap = int(chunker_cfg.get("child_overlap", 30))
        return _chunk_parent_child(
            blocks, doc_id, parent_tokens, parent_overlap, child_tokens, child_overlap, tc
        )

    raise ValueError(f"Unknown chunker type: {ctype}")
