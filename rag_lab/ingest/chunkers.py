"""Token-aware chunkers using intfloat/multilingual-e5-small tokenizer.

Supports:
  - fixed: N-token sliding window with M-token overlap (default 400/60)
  - recursive: respects heading_path and paragraphs up to N tokens with M overlap;
               short headings (<20 tokens) attach to the next block instead of
               creating standalone tiny chunks.
  - parent_child: parent chunks (~600 tokens) + child chunks (~150 tokens) linked by parent_id.

Supports both PDF (page_start/page_end ints) and DOCX (page_start/page_end=None,
with section_index and paragraph_range).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

TOKENIZER_NAME = "intfloat/multilingual-e5-small"
SHORT_HEADING_MAX_TOKENS = 20


@lru_cache(maxsize=1)
def get_tokenizer():
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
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


def _page_bounds(pages: List[Optional[int]]) -> Tuple[Optional[int], Optional[int]]:
    valid = [p for p in pages if p is not None]
    if not valid:
        return None, None
    return min(valid), max(valid)


def _para_range(p_indices: List[Optional[int]]) -> Optional[List[int]]:
    valid = [p for p in p_indices if p is not None]
    if not valid:
        return None
    return [min(valid), max(valid)]


def _chunk_fixed(
    blocks: List[Dict[str, Any]],
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
) -> List[Dict[str, Any]]:
    """Fixed token window over non-table blocks; tables stay intact or split by rows."""
    chunks: List[Dict[str, Any]] = []
    # Each entry: (page, text, heading_path, section_index, paragraph_index)
    text_buf: List[Tuple[Optional[int], str, List[str], Optional[int], Optional[int]]] = []

    def flush_text_buf() -> None:
        if not text_buf:
            return
        token_ids: List[int] = []
        token_pages: List[Optional[int]] = []
        token_pidx: List[Optional[int]] = []
        token_sidx: List[Optional[int]] = []
        first_heading = text_buf[0][2]

        for idx, (page, txt, _, sidx, pidx) in enumerate(text_buf):
            piece = txt if idx == 0 else "\n\n" + txt
            ids = counter.encode(piece)
            token_ids.extend(ids)
            token_pages.extend([page] * len(ids))
            token_pidx.extend([pidx] * len(ids))
            token_sidx.extend([sidx] * len(ids))

        text_buf.clear()
        if not token_ids:
            return

        step = max(1, max_tokens - min(overlap, max_tokens - 1))
        for start in range(0, len(token_ids), step):
            end = min(len(token_ids), start + max_tokens)
            win_ids = token_ids[start:end]
            p_start, p_end = _page_bounds(token_pages[start:end])
            prange = _para_range(token_pidx[start:end])
            valid_secs = [s for s in token_sidx[start:end] if s is not None]
            s_idx = valid_secs[0] if valid_secs else None
            decoded = counter.decode(win_ids)
            if decoded:
                chunks.append(
                    {
                        "text": decoded,
                        "n_tokens": counter.count(decoded),
                        "page_start": p_start,
                        "page_end": p_end,
                        "section_index": s_idx,
                        "paragraph_range": prange,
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
        page = b.get("page")
        hpath = list(b.get("heading_path") or [])
        sidx = b.get("section_index")
        pidx = b.get("paragraph_index")

        if btype == "table":
            flush_text_buf()
            for tchunk in split_table_to_chunks(txt, max_tokens, counter):
                chunks.append(
                    {
                        "text": tchunk,
                        "n_tokens": counter.count(tchunk),
                        "page_start": page,
                        "page_end": page,
                        "section_index": sidx,
                        "paragraph_range": [pidx, pidx] if pidx is not None else None,
                        "heading_path": hpath,
                        "block_type": "table",
                    }
                )
        else:
            text_buf.append((page, txt, hpath, sidx, pidx))

    flush_text_buf()
    return chunks


def _chunk_recursive(
    blocks: List[Dict[str, Any]],
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
) -> List[Dict[str, Any]]:
    """Structure-aware chunker: respects heading_path, paragraphs, and table boundaries.

    Short headings (< 20 tokens) are buffered and attached to the next content block
    rather than emitted as tiny standalone chunks.
    """
    chunks: List[Dict[str, Any]] = []
    cur_parts: List[str] = []
    cur_pages: List[Optional[int]] = []
    cur_pidx: List[Optional[int]] = []
    cur_sidx: Optional[int] = None
    cur_heading: List[str] = []

    # Buffer for short headings (<20 tokens) waiting to attach to next block
    pending_headings: List[Tuple[str, Optional[int], Optional[int], Optional[int], List[str]]] = []

    def emit_current(carry_overlap: bool = False) -> None:
        nonlocal cur_parts, cur_pages, cur_pidx
        if not cur_parts:
            return
        joined = "\n\n".join(cur_parts).strip()
        if joined:
            p_start, p_end = _page_bounds(cur_pages)
            prange = _para_range(cur_pidx)
            chunks.append(
                {
                    "text": joined,
                    "n_tokens": counter.count(joined),
                    "page_start": p_start,
                    "page_end": p_end,
                    "section_index": cur_sidx,
                    "paragraph_range": prange,
                    "heading_path": list(cur_heading),
                    "block_type": "paragraph",
                }
            )
            if carry_overlap and overlap > 0:
                ov = _tail_overlap_text(joined, overlap, counter)
                last_p = cur_pages[-1] if cur_pages else None
                last_pi = cur_pidx[-1] if cur_pidx else None
                cur_parts = [ov] if ov else []
                cur_pages = [last_p] if ov else []
                cur_pidx = [last_pi] if ov else []
                return
        cur_parts = []
        cur_pages = []
        cur_pidx = []

    def consume_pending_prefix() -> Tuple[str, List[Optional[int]], List[Optional[int]]]:
        if not pending_headings:
            return "", [], []
        texts = [h[0] for h in pending_headings]
        pgs = [h[1] for h in pending_headings]
        pis = [h[2] for h in pending_headings]
        pending_headings.clear()
        return "\n".join(texts), pgs, pis

    def add_unit(
        unit_text: str,
        page: Optional[int],
        pidx: Optional[int],
        sidx: Optional[int],
        hpath: List[str],
    ) -> None:
        nonlocal cur_heading, cur_sidx
        prefix, p_pgs, p_pis = consume_pending_prefix()
        if prefix:
            unit_text = f"{prefix}\n\n{unit_text}"

        if hpath != cur_heading and cur_parts:
            emit_current(carry_overlap=False)
        cur_heading = list(hpath)
        if sidx is not None:
            cur_sidx = sidx

        candidate = "\n\n".join(cur_parts + [unit_text]).strip()
        if counter.count(candidate) <= max_tokens:
            cur_parts.append(unit_text)
            cur_pages.extend(p_pgs + [page])
            cur_pidx.extend(p_pis + [pidx])
            return

        if cur_parts:
            emit_current(carry_overlap=True)
            candidate_after = "\n\n".join(cur_parts + [unit_text]).strip()
            if counter.count(candidate_after) <= max_tokens:
                cur_parts.append(unit_text)
                cur_pages.extend(p_pgs + [page])
                cur_pidx.extend(p_pis + [pidx])
                return
            cur_parts.clear()
            cur_pages.clear()
            cur_pidx.clear()

        if counter.count(unit_text) <= max_tokens:
            cur_parts.append(unit_text)
            cur_pages.extend(p_pgs + [page])
            cur_pidx.extend(p_pis + [pidx])
            return

        # Unit exceeds max_tokens: split by sentences, then fixed tokens
        for sent in _split_sentences(unit_text):
            if counter.count(sent) <= max_tokens:
                cand_s = "\n\n".join(cur_parts + [sent]).strip()
                if counter.count(cand_s) <= max_tokens:
                    cur_parts.append(sent)
                    cur_pages.append(page)
                    cur_pidx.append(pidx)
                else:
                    emit_current(carry_overlap=True)
                    if counter.count("\n\n".join(cur_parts + [sent]).strip()) > max_tokens:
                        cur_parts.clear()
                        cur_pages.clear()
                        cur_pidx.clear()
                    cur_parts.append(sent)
                    cur_pages.append(page)
                    cur_pidx.append(pidx)
            else:
                emit_current(carry_overlap=False)
                for sub in _split_long_text_fixed(sent, max_tokens, overlap, counter):
                    chunks.append(
                        {
                            "text": sub,
                            "n_tokens": counter.count(sub),
                            "page_start": page,
                            "page_end": page,
                            "section_index": sidx,
                            "paragraph_range": [pidx, pidx] if pidx is not None else None,
                            "heading_path": list(hpath),
                            "block_type": "paragraph",
                        }
                    )

    for b in blocks:
        btype = b.get("block_type", "paragraph")
        txt = (b.get("text") or "").strip()
        if not txt:
            continue
        page = b.get("page")
        hpath = list(b.get("heading_path") or [])
        sidx = b.get("section_index")
        pidx = b.get("paragraph_index")

        if btype == "table":
            emit_current(carry_overlap=False)
            prefix, p_pgs, p_pis = consume_pending_prefix()
            tchunks = split_table_to_chunks(txt, max_tokens, counter)
            for idx_t, tchunk in enumerate(tchunks):
                full_t = tchunk
                if idx_t == 0 and prefix and counter.count(f"{prefix}\n\n{tchunk}") <= max_tokens:
                    full_t = f"{prefix}\n\n{tchunk}"
                p_start, p_end = _page_bounds((p_pgs if idx_t == 0 else []) + [page])
                prange = _para_range((p_pis if idx_t == 0 else []) + [pidx])
                chunks.append(
                    {
                        "text": full_t,
                        "n_tokens": counter.count(full_t),
                        "page_start": p_start,
                        "page_end": p_end,
                        "section_index": sidx,
                        "paragraph_range": prange,
                        "heading_path": hpath,
                        "block_type": "table",
                    }
                )
        elif btype == "heading":
            emit_current(carry_overlap=False)
            if counter.count(txt) < SHORT_HEADING_MAX_TOKENS:
                pending_headings.append((txt, page, pidx, sidx, hpath))
            else:
                add_unit(txt, page, pidx, sidx, hpath)
        else:
            add_unit(txt, page, pidx, sidx, hpath)

    # If trailing short headings remained at EOF with no following block, append to last chunk if it fits
    if pending_headings:
        prefix, p_pgs, p_pis = consume_pending_prefix()
        if cur_parts and counter.count("\n\n".join(cur_parts + [prefix])) <= max_tokens:
            cur_parts.append(prefix)
            cur_pages.extend(p_pgs)
            cur_pidx.extend(p_pis)
        elif chunks and chunks[-1]["block_type"] != "table" and counter.count(chunks[-1]["text"] + "\n\n" + prefix) <= max_tokens:
            chunks[-1]["text"] = chunks[-1]["text"] + "\n\n" + prefix
            chunks[-1]["n_tokens"] = counter.count(chunks[-1]["text"])
        else:
            cur_parts.append(prefix)
            cur_pages.extend(p_pgs)
            cur_pidx.extend(p_pis)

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
                    "section_index": parent.get("section_index"),
                    "paragraph_index": parent["paragraph_range"][0] if parent.get("paragraph_range") else None,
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
                    "section_index": parent.get("section_index"),
                    "paragraph_range": parent.get("paragraph_range"),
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
