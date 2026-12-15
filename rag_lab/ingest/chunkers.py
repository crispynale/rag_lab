"""Token-aware chunkers using intfloat/multilingual-e5-small tokenizer.

Enforces `max_tokens_hard` (default 480, safely below e5-small's 512 limit)
across fixed, recursive, and parent_child chunkers.

Table handling:
  - Alignment spaces inside Markdown tables are collapsed before token counting.
  - Tables fit in one chunk if <= target limit, else split by rows repeating header.
  - If a single row + table header exceeds `max_tokens_hard`, that row is split
    by cell/sentence boundaries with the table header repeated and `row_split=True`.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

TOKENIZER_NAME = "intfloat/multilingual-e5-small"
SHORT_HEADING_MAX_TOKENS = 20
DEFAULT_MAX_TOKENS_HARD = 480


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


def collapse_markdown_table_spaces(table_text: str) -> str:
    """Collapse Docling/Markdown alignment padding spaces inside cells and separator."""
    out_lines: List[str] = []
    for line in table_text.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("|") and s.endswith("|"):
            if re.match(r"^\|[\s:\-\|]+\|$", s):
                cols = [c.strip() for c in s.strip("|").split("|")]
                out_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
            else:
                cells = [re.sub(r"[ \t]{2,}", " ", c).strip() for c in s.strip("|").split("|")]
                out_lines.append("| " + " | ".join(cells) + " |")
        else:
            out_lines.append(re.sub(r"[ \t]{2,}", " ", s))
    return "\n".join(out_lines)


def _enforce_hard_limit_text(text: str, max_tokens_hard: int, counter: TokenCounter) -> List[str]:
    """Guarantee every returned text piece has counter.count(piece) <= max_tokens_hard."""
    if counter.count(text) <= max_tokens_hard:
        return [text]
    ids = counter.encode(text)
    out: List[str] = []
    start = 0
    while start < len(ids):
        end = min(len(ids), start + max_tokens_hard)
        # Shrink by 1 if BPE decode+re-encode adds a boundary token
        decoded = counter.decode(ids[start:end])
        while end > start + 1 and counter.count(decoded) > max_tokens_hard:
            end -= 1
            decoded = counter.decode(ids[start:end])
        if decoded:
            out.append(decoded)
        start = end
    return out


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_oversized_table_row(
    header_block: str,
    row_line: str,
    max_tokens_hard: int,
    counter: TokenCounter,
) -> List[Tuple[str, bool]]:
    """Split a single oversized Markdown table row by cell/sentence boundaries, repeating header."""
    # Ensure header_block itself leaves room for content
    if counter.count(header_block) >= max_tokens_hard - 30:
        header_block = _enforce_hard_limit_text(header_block, max(40, max_tokens_hard // 3), counter)[0]

    raw_cells = [c.strip() for c in row_line.strip().strip("|").split("|")]
    header_cols = [c.strip() for c in header_block.splitlines()[0].strip().strip("|").split("|")]

    # Build labeled cell segments: "ColName: cell_value" or split long cells by sentences
    segments: List[str] = []
    for idx, cell in enumerate(raw_cells):
        if not cell:
            continue
        col_label = header_cols[idx] if idx < len(header_cols) and header_cols[idx] else f"Col{idx + 1}"
        entry = f"{col_label}: {cell}"
        if counter.count(f"{header_block}\n| {entry} |") <= max_tokens_hard:
            segments.append(entry)
        else:
            # Split long cell text by sentences, then hard token limit
            overhead = counter.count(header_block) + counter.count(f"| {col_label}:  |") + 2
            avail = max(5, max_tokens_hard - overhead)
            sents = _split_sentences(cell)
            cur_s: List[str] = []
            for s in sents:
                if counter.count(s) > avail:
                    if cur_s:
                        segments.append(f"{col_label}: {' '.join(cur_s)}")
                        cur_s = []
                    for sub in _enforce_hard_limit_text(s, avail, counter):
                        segments.append(f"{col_label}: {sub}")
                else:
                    cand = " ".join(cur_s + [s])
                    if counter.count(cand) <= avail:
                        cur_s.append(s)
                    else:
                        if cur_s:
                            segments.append(f"{col_label}: {' '.join(cur_s)}")
                        cur_s = [s]
            if cur_s:
                segments.append(f"{col_label}: {' '.join(cur_s)}")

    if not segments:
        # Fallback: hard split raw row line
        avail = max(5, max_tokens_hard - counter.count(header_block) - 4)
        return [(f"{header_block}\n{sub}", True) for sub in _enforce_hard_limit_text(row_line, avail, counter)]

    # Pack segments into continuation chunks with repeated header_block
    results: List[Tuple[str, bool]] = []
    cur_segs: List[str] = []
    for seg in segments:
        row_repr = "| " + " ; ".join(cur_segs + [seg]) + " |"
        cand = f"{header_block}\n{row_repr}"
        if counter.count(cand) <= max_tokens_hard:
            cur_segs.append(seg)
        else:
            if cur_segs:
                results.append((f"{header_block}\n| {' ; '.join(cur_segs)} |", True))
                cur_segs = []
            single_cand = f"{header_block}\n| {seg} |"
            if counter.count(single_cand) <= max_tokens_hard:
                cur_segs = [seg]
            else:
                avail = max(5, max_tokens_hard - counter.count(header_block) - 4)
                for sub in _enforce_hard_limit_text(seg, avail, counter):
                    results.append((f"{header_block}\n| {sub} |", True))

    if cur_segs:
        final_chunk = f"{header_block}\n| {' ; '.join(cur_segs)} |"
        if counter.count(final_chunk) <= max_tokens_hard:
            results.append((final_chunk, True))
        else:
            avail = max(5, max_tokens_hard - counter.count(header_block) - 4)
            for sub in _enforce_hard_limit_text(" ; ".join(cur_segs), avail, counter):
                results.append((f"{header_block}\n| {sub} |", True))

    return results


def split_table_to_chunks(
    table_text: str,
    max_tokens: int,
    counter: TokenCounter,
    max_tokens_hard: int = DEFAULT_MAX_TOKENS_HARD,
) -> List[Tuple[str, bool]]:
    """Return list of (chunk_text, row_split) with every chunk guaranteed <= max_tokens_hard."""
    cleaned = collapse_markdown_table_spaces(table_text)
    if not cleaned:
        return []
    effective_target = min(max_tokens, max_tokens_hard)
    if counter.count(cleaned) <= effective_target:
        return [(cleaned, False)]

    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [(sub, True) for sub in _enforce_hard_limit_text(cleaned, max_tokens_hard, counter)]

    has_md_sep = bool(re.match(r"^\s*\|[\s:\-\|]+\|\s*$", lines[1]))
    if has_md_sep:
        header_lines = lines[:2]
        body_lines = lines[2:]
    else:
        header_lines = lines[:1]
        body_lines = lines[1:]

    header_block = "\n".join(header_lines)
    chunks: List[Tuple[str, bool]] = []
    cur_rows: List[str] = []

    for row in body_lines:
        single_row_cand = f"{header_block}\n{row}"
        if counter.count(single_row_cand) > max_tokens_hard:
            if cur_rows:
                chunks.append(("\n".join([header_block] + cur_rows), False))
                cur_rows = []
            chunks.extend(_split_oversized_table_row(header_block, row, max_tokens_hard, counter))
            continue

        candidate = "\n".join([header_block] + cur_rows + [row])
        if counter.count(candidate) <= effective_target:
            cur_rows.append(row)
        elif not cur_rows and counter.count(candidate) <= max_tokens_hard:
            cur_rows.append(row)
        else:
            if cur_rows:
                chunks.append(("\n".join([header_block] + cur_rows), False))
            cur_rows = [row]

    if cur_rows:
        chunks.append(("\n".join([header_block] + cur_rows), False))
    return chunks


def _split_long_text_fixed(
    text: str,
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
    max_tokens_hard: int = DEFAULT_MAX_TOKENS_HARD,
) -> List[str]:
    limit = min(max_tokens, max_tokens_hard)
    ids = counter.encode(text)
    if not ids:
        return []
    if len(ids) <= limit and counter.count(text.strip()) <= max_tokens_hard:
        return [text.strip()]
    step = max(1, limit - min(overlap, limit - 1))
    out: List[str] = []
    for start in range(0, len(ids), step):
        end = min(len(ids), start + limit)
        decoded = counter.decode(ids[start:end])
        while end > start + 1 and counter.count(decoded) > max_tokens_hard:
            end -= 1
            decoded = counter.decode(ids[start:end])
        if decoded:
            out.append(decoded)
        if start + limit >= len(ids):
            break
    return out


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
    max_tokens_hard: int = DEFAULT_MAX_TOKENS_HARD,
) -> List[Dict[str, Any]]:
    limit = min(max_tokens, max_tokens_hard)
    chunks: List[Dict[str, Any]] = []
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

        step = max(1, limit - min(overlap, limit - 1))
        for start in range(0, len(token_ids), step):
            end = min(len(token_ids), start + limit)
            decoded = counter.decode(token_ids[start:end])
            while end > start + 1 and counter.count(decoded) > max_tokens_hard:
                end -= 1
                decoded = counter.decode(token_ids[start:end])
            p_start, p_end = _page_bounds(token_pages[start:end])
            prange = _para_range(token_pidx[start:end])
            valid_secs = [s for s in token_sidx[start:end] if s is not None]
            s_idx = valid_secs[0] if valid_secs else None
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
                        "row_split": False,
                    }
                )
            if start + limit >= len(token_ids):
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
            for tchunk, is_row_split in split_table_to_chunks(txt, limit, counter, max_tokens_hard=max_tokens_hard):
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
                        "row_split": is_row_split,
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
    max_tokens_hard: int = DEFAULT_MAX_TOKENS_HARD,
) -> List[Dict[str, Any]]:
    limit = min(max_tokens, max_tokens_hard)
    chunks: List[Dict[str, Any]] = []
    cur_parts: List[str] = []
    cur_pages: List[Optional[int]] = []
    cur_pidx: List[Optional[int]] = []
    cur_sidx: Optional[int] = None
    cur_heading: List[str] = []
    pending_headings: List[Tuple[str, Optional[int], Optional[int], Optional[int], List[str]]] = []

    def emit_current(carry_overlap: bool = False) -> None:
        nonlocal cur_parts, cur_pages, cur_pidx
        if not cur_parts:
            return
        joined = "\n\n".join(cur_parts).strip()
        if joined:
            p_start, p_end = _page_bounds(cur_pages)
            prange = _para_range(cur_pidx)
            for piece in _enforce_hard_limit_text(joined, max_tokens_hard, counter):
                chunks.append(
                    {
                        "text": piece,
                        "n_tokens": counter.count(piece),
                        "page_start": p_start,
                        "page_end": p_end,
                        "section_index": cur_sidx,
                        "paragraph_range": prange,
                        "heading_path": list(cur_heading),
                        "block_type": "paragraph",
                        "row_split": False,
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
        if counter.count(candidate) <= limit:
            cur_parts.append(unit_text)
            cur_pages.extend(p_pgs + [page])
            cur_pidx.extend(p_pis + [pidx])
            return

        if cur_parts:
            emit_current(carry_overlap=True)
            candidate_after = "\n\n".join(cur_parts + [unit_text]).strip()
            if counter.count(candidate_after) <= limit:
                cur_parts.append(unit_text)
                cur_pages.extend(p_pgs + [page])
                cur_pidx.extend(p_pis + [pidx])
                return
            cur_parts.clear()
            cur_pages.clear()
            cur_pidx.clear()

        if counter.count(unit_text) <= limit:
            cur_parts.append(unit_text)
            cur_pages.extend(p_pgs + [page])
            cur_pidx.extend(p_pis + [pidx])
            return

        for sent in _split_sentences(unit_text):
            if counter.count(sent) <= limit:
                cand_s = "\n\n".join(cur_parts + [sent]).strip()
                if counter.count(cand_s) <= limit:
                    cur_parts.append(sent)
                    cur_pages.append(page)
                    cur_pidx.append(pidx)
                else:
                    emit_current(carry_overlap=True)
                    if counter.count("\n\n".join(cur_parts + [sent]).strip()) > limit:
                        cur_parts.clear()
                        cur_pages.clear()
                        cur_pidx.clear()
                    cur_parts.append(sent)
                    cur_pages.append(page)
                    cur_pidx.append(pidx)
            else:
                emit_current(carry_overlap=False)
                for sub in _split_long_text_fixed(sent, limit, overlap, counter, max_tokens_hard=max_tokens_hard):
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
                            "row_split": False,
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
            tchunks = split_table_to_chunks(txt, limit, counter, max_tokens_hard=max_tokens_hard)
            for idx_t, (tchunk, is_row_split) in enumerate(tchunks):
                full_t = tchunk
                if idx_t == 0 and prefix and counter.count(f"{prefix}\n\n{tchunk}") <= limit:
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
                        "row_split": is_row_split,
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

    if pending_headings:
        prefix, p_pgs, p_pis = consume_pending_prefix()
        if cur_parts and counter.count("\n\n".join(cur_parts + [prefix])) <= limit:
            cur_parts.append(prefix)
            cur_pages.extend(p_pgs)
            cur_pidx.extend(p_pis)
        elif chunks and chunks[-1]["block_type"] != "table" and counter.count(chunks[-1]["text"] + "\n\n" + prefix) <= limit:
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
    max_tokens_hard: int = DEFAULT_MAX_TOKENS_HARD,
) -> List[Dict[str, Any]]:
    parent_limit = min(parent_tokens, max_tokens_hard)
    child_limit = min(child_tokens, max_tokens_hard)
    parents = _chunk_recursive(blocks, parent_limit, parent_overlap, counter, max_tokens_hard=max_tokens_hard)
    output: List[Dict[str, Any]] = []

    for p_idx, parent in enumerate(parents):
        parent_id = f"{doc_id}__p{p_idx:04d}"
        parent_entry = dict(parent)
        parent_entry["chunk_id"] = parent_id
        parent_entry["parent_id"] = None
        output.append(parent_entry)

        if parent["block_type"] == "table":
            child_pairs = split_table_to_chunks(parent["text"], child_limit, counter, max_tokens_hard=max_tokens_hard)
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
            child_objs = _chunk_recursive(child_blocks, child_limit, child_overlap, counter, max_tokens_hard=max_tokens_hard)
            child_pairs = [(c["text"], c.get("row_split", False)) for c in child_objs]

        for c_idx, (ctext, is_rs) in enumerate(child_pairs):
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
                    "row_split": is_rs,
                }
            )

    return output


def chunk_blocks(
    blocks: List[Dict[str, Any]],
    doc_id: str,
    chunker_cfg: Dict[str, Any],
    counter: Optional[TokenCounter] = None,
) -> List[Dict[str, Any]]:
    tc = counter or TokenCounter()
    ctype = (chunker_cfg.get("type") or "fixed").strip().lower()
    max_tokens_hard = int(chunker_cfg.get("max_tokens_hard", DEFAULT_MAX_TOKENS_HARD))

    if ctype == "fixed":
        max_tokens = int(chunker_cfg.get("chunk_size", 400))
        overlap = int(chunker_cfg.get("chunk_overlap", 60))
        raw = _chunk_fixed(blocks, max_tokens, overlap, tc, max_tokens_hard=max_tokens_hard)
        for i, item in enumerate(raw):
            item["chunk_id"] = f"{doc_id}__c{i:04d}"
            item["parent_id"] = None
        return raw

    if ctype == "recursive":
        max_tokens = int(chunker_cfg.get("chunk_size", 400))
        overlap = int(chunker_cfg.get("chunk_overlap", 60))
        raw = _chunk_recursive(blocks, max_tokens, overlap, tc, max_tokens_hard=max_tokens_hard)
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
            blocks,
            doc_id,
            parent_tokens,
            parent_overlap,
            child_tokens,
            child_overlap,
            tc,
            max_tokens_hard=max_tokens_hard,
        )

    raise ValueError(f"Unknown chunker type: {ctype}")
