"""Configurable document text cleaning with per-step character removal stats."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

DEFAULT_CLEANING_FLAGS: Dict[str, Any] = {
    "remove_headers_footers": True,
    "header_footer_zone_ratio": 0.08,
    "header_footer_min_page_ratio": 0.40,
    "clean_pua_and_bullets": True,
    "fix_hyphenation": True,
    "normalize_whitespace": True,
    "unicode_nfkc": True,
}

# Patterns for standalone page numbers in top/bottom zones
PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$"),
    re.compile(r"^\s*(?:page|p\.|стр\.?|страница|бет)\s*\d{1,4}(?:\s*(?:of|из|/)\s*\d{1,4})?\s*$", re.I),
    re.compile(r"^\s*\d{1,4}\s*(?:of|из|/)\s*\d{1,4}\s*$", re.I),
]

BULLET_CHARS = "\u2022\u2023\u25e6\u2043\u2219\u25aa\u25ab\u25cf\u25cb\uf0b7\uf0a7\uf0d8\uf0fc\uf076"


def _normalize_for_repeat_check(line: str) -> str:
    """Normalize a line so page numbers ('Page 2 of 27' vs 'Page 3 of 27') match."""
    s = re.sub(r"\d+", "#", line.strip().lower())
    s = re.sub(r"\s+", " ", s)
    return s


def _is_standalone_page_number(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return any(p.match(s) for p in PAGE_NUMBER_PATTERNS)


def _is_in_margin_zone(block: Dict[str, Any], zone_ratio: float) -> Tuple[bool, bool]:
    """Return (is_top_zone, is_bottom_zone) using bbox if available."""
    bbox = block.get("bbox")
    page_h = block.get("page_height")
    if bbox and page_h and page_h > 0:
        _, y0, _, y1 = bbox
        in_top = (y0 / page_h) <= zone_ratio
        in_bottom = (y1 / page_h) >= (1.0 - zone_ratio)
        return in_top, in_bottom
    return False, False


def detect_repeating_headers_footers(
    blocks: List[Dict[str, Any]],
    zone_ratio: float = 0.08,
    min_page_ratio: float = 0.40,
) -> Set[str]:
    """Find normalized lines repeating on >= min_page_ratio of pages in top/bottom zones."""
    pages_seen: Set[int] = {int(b.get("page", 1)) for b in blocks}
    total_pages = len(pages_seen)
    if total_pages < 3:
        return set()

    has_bboxes = any(b.get("bbox") and b.get("page_height") for b in blocks)

    # Track on which pages each normalized candidate line appears
    line_pages: Dict[str, Set[int]] = {}

    if has_bboxes:
        for b in blocks:
            page = int(b.get("page", 1))
            in_top, in_bottom = _is_in_margin_zone(b, zone_ratio)
            if not (in_top or in_bottom):
                continue
            for raw_line in (b.get("text") or "").splitlines():
                norm = _normalize_for_repeat_check(raw_line)
                if len(norm) >= 3:
                    line_pages.setdefault(norm, set()).add(page)
    else:
        # Fallback when parser/test blocks lack bbox: check first 2 and last 2 lines per page
        by_page: Dict[int, List[str]] = {}
        for b in blocks:
            page = int(b.get("page", 1))
            for raw_line in (b.get("text") or "").splitlines():
                if raw_line.strip():
                    by_page.setdefault(page, []).append(raw_line)
        for page, lines in by_page.items():
            candidates = lines[:2] + lines[-2:]
            for raw_line in candidates:
                norm = _normalize_for_repeat_check(raw_line)
                if len(norm) >= 3:
                    line_pages.setdefault(norm, set()).add(page)

    threshold = max(2, int(total_pages * min_page_ratio + 0.9999))
    repeating = {norm for norm, pgs in line_pages.items() if len(pgs) >= threshold}
    return repeating


def _remove_headers_footers_from_blocks(
    blocks: List[Dict[str, Any]],
    zone_ratio: float,
    min_page_ratio: float,
) -> Tuple[List[Dict[str, Any]], int]:
    repeating = detect_repeating_headers_footers(blocks, zone_ratio=zone_ratio, min_page_ratio=min_page_ratio)
    has_bboxes = any(b.get("bbox") and b.get("page_height") for b in blocks)

    chars_removed = 0
    cleaned_blocks: List[Dict[str, Any]] = []

    # Group indices by page for fallback mode
    page_block_indices: Dict[int, List[int]] = {}
    for idx, b in enumerate(blocks):
        page_block_indices.setdefault(int(b.get("page", 1)), []).append(idx)

    for idx, b in enumerate(blocks):
        text = b.get("text") or ""
        if not text:
            cleaned_blocks.append(dict(b))
            continue

        page = int(b.get("page", 1))
        if has_bboxes:
            in_top, in_bottom = _is_in_margin_zone(b, zone_ratio)
            in_margin = in_top or in_bottom
        else:
            p_indices = page_block_indices.get(page, [])
            in_margin = bool(p_indices and (idx == p_indices[0] or idx == p_indices[-1]))

        if not in_margin:
            cleaned_blocks.append(dict(b))
            continue

        lines = text.splitlines()
        kept_lines: List[str] = []
        for line in lines:
            norm = _normalize_for_repeat_check(line)
            if norm in repeating or _is_standalone_page_number(line):
                chars_removed += len(line)
                continue
            kept_lines.append(line)

        new_text = "\n".join(kept_lines).strip()
        if len(new_text) < len(text) and chars_removed == 0:
            chars_removed += max(0, len(text) - len(new_text))

        if new_text:
            nb = dict(b)
            nb["text"] = new_text
            cleaned_blocks.append(nb)

    return cleaned_blocks, chars_removed


def _clean_pua_and_bullets(text: str, is_table: bool = False) -> Tuple[str, int]:
    orig_len = len(text)
    if not is_table:
        # Replace leading PUA or bullet glyphs at start of lines with "- "
        text = re.sub(
            rf"(?m)^[ \t]*[\uE000-\uF8FF{re.escape(BULLET_CHARS)}]+[ \t]*",
            "- ",
            text,
        )
    # Remove any remaining Private Use Area glyphs
    text = re.sub(r"[\uE000-\uF8FF]+", "", text)
    removed = max(0, orig_len - len(text))
    return text, removed


def _fix_hyphenation(text: str, is_table: bool = False) -> Tuple[str, int]:
    if is_table:
        return text, 0
    orig_len = len(text)
    # Join words broken by hyphen at end of line (RU + EN)
    text = re.sub(
        r"([а-яёА-ЯЁa-zA-Z]{2,})-[ \t]*\n[ \t]*([а-яёa-z]{2,})",
        r"\1\2",
        text,
    )
    removed = max(0, orig_len - len(text))
    return text, removed


def _normalize_whitespace(text: str, is_table: bool = False) -> Tuple[str, int]:
    orig_len = len(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if is_table:
        # Keep table rows intact, just trim trailing spaces per line
        text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    else:
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
    removed = max(0, orig_len - len(text))
    return text, removed


def _unicode_nfkc(text: str) -> Tuple[str, int]:
    orig_len = len(text)
    out = unicodedata.normalize("NFKC", text)
    removed = max(0, orig_len - len(out))
    return out, removed


def clean_blocks(
    blocks: List[Dict[str, Any]],
    flags: Dict[str, Any] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Run configured cleaning pipeline on document blocks.

    Returns (cleaned_blocks, stats_dict) where stats_dict records chars removed per step.
    """
    cfg = {**DEFAULT_CLEANING_FLAGS, **(flags or {})}
    stats: Dict[str, int] = {
        "remove_headers_footers": 0,
        "clean_pua_and_bullets": 0,
        "fix_hyphenation": 0,
        "normalize_whitespace": 0,
        "unicode_nfkc": 0,
        "total_chars_removed": 0,
    }

    working = [dict(b) for b in blocks]

    if cfg.get("remove_headers_footers", True):
        working, rem = _remove_headers_footers_from_blocks(
            working,
            zone_ratio=float(cfg.get("header_footer_zone_ratio", 0.08)),
            min_page_ratio=float(cfg.get("header_footer_min_page_ratio", 0.40)),
        )
        stats["remove_headers_footers"] += rem

    out_blocks: List[Dict[str, Any]] = []
    for b in working:
        text = b.get("text") or ""
        is_table = b.get("block_type") == "table"

        if cfg.get("clean_pua_and_bullets", True):
            text, rem = _clean_pua_and_bullets(text, is_table=is_table)
            stats["clean_pua_and_bullets"] += rem

        if cfg.get("fix_hyphenation", True):
            text, rem = _fix_hyphenation(text, is_table=is_table)
            stats["fix_hyphenation"] += rem

        if cfg.get("unicode_nfkc", True):
            text, rem = _unicode_nfkc(text)
            stats["unicode_nfkc"] += rem

        if cfg.get("normalize_whitespace", True):
            text, rem = _normalize_whitespace(text, is_table=is_table)
            stats["normalize_whitespace"] += rem

        if text:
            nb = dict(b)
            nb["text"] = text
            out_blocks.append(nb)

    stats["total_chars_removed"] = (
        stats["remove_headers_footers"]
        + stats["clean_pua_and_bullets"]
        + stats["fix_hyphenation"]
        + stats["normalize_whitespace"]
        + stats["unicode_nfkc"]
    )
    return out_blocks, stats
