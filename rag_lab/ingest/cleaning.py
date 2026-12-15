"""Unified configurable document text cleaning (parser-agnostic for PDFs).

Includes:
  - Unified PDF header/footer removal via PyMuPDF bbox (default zone 12%, >=40% pages)
  - PUA/bullet normalization, hyphenation repair, Unicode NFKC, whitespace normalization
  - Optional `normalize_mixed_script` (default OFF): fixes Cyrillic/Latin homoglyphs
    in mixed-script words (len >= 4) using the dominant script of the word, skipping
    uppercase acronyms <= 3 and configured brand_allowlist.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pymupdf

DEFAULT_BRAND_ALLOWLIST: List[str] = [
    "eQyzmet",
    "eGov",
    "iPhone",
    "macOS",
    "OneDrive",
    "SharePoint",
    "PowerPoint",
    "JavaScript",
    "TypeScript",
    "LinkedIn",
    "YouTube",
    "KazNMU",
    "AlmaU",
    "KEGOC",
    "KASE",
    "AITU",
    "IITU",
    "QIC",
    "KMG",
    "LLP",
    "NJSC",
    "JSC",
    "ISO",
]

DEFAULT_CLEANING_FLAGS: Dict[str, Any] = {
    "enabled": True,
    "remove_headers_footers": True,
    "header_footer_zone_ratio": 0.12,
    "header_footer_min_page_ratio": 0.40,
    "clean_pua_and_bullets": True,
    "fix_hyphenation": True,
    "normalize_whitespace": True,
    "unicode_nfkc": True,
    "normalize_mixed_script": False,
    "brand_allowlist": DEFAULT_BRAND_ALLOWLIST,
}

PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$"),
    re.compile(r"^\s*(?:page|p\.|стр\.?|страница|бет)\s*\d{1,4}(?:\s*(?:of|из|/)\s*\d{1,4})?\s*$", re.I),
    re.compile(r"^\s*\d{1,4}\s*(?:of|из|/)\s*\d{1,4}\s*$", re.I),
]

BULLET_CHARS = "\u2022\u2023\u25e6\u2043\u2219\u25aa\u25ab\u25cf\u25cb\uf0b7\uf0a7\uf0d8\uf0fc\uf076"

LAT_TO_CYR = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К",
    "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
})

CYR_TO_LAT = str.maketrans({
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K",
    "М": "M", "О": "O", "Р": "P", "Т": "T", "Х": "X",
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
})

_LETTER_WORD_RE = re.compile(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]+")
_CYR_RE = re.compile(r"[а-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]")
_LAT_RE = re.compile(r"[a-zA-Z]")


def normalize_template_line(line: str) -> str:
    """Normalize a line for header/footer matching: digits -> '#', collapse spaces, preserve case."""
    s = line.strip()
    s = re.sub(r"^#{1,6}\s+", "", s)
    s = re.sub(r"[*_`]+", "", s)
    s = re.sub(r"\d+", "#", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _is_standalone_page_number(line: str) -> bool:
    s = re.sub(r"^#{1,6}\s+", "", line.strip())
    s = re.sub(r"[*_`]+", "", s).strip()
    if not s:
        return False
    return any(p.match(s) for p in PAGE_NUMBER_PATTERNS)


def detect_pdf_header_footer_map(
    pdf_path: Path,
    zone_ratio: float = 0.12,
    min_page_ratio: float = 0.40,
) -> Dict[int, Set[str]]:
    """Detect repeating top/bottom margin lines directly from PDF via PyMuPDF bbox."""
    line_pages: Dict[str, Set[int]] = {}
    page_margin_lines: Dict[int, Set[str]] = {}

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        if total_pages < 3:
            return {}

        for page_no, page in enumerate(doc, start=1):
            page_h = float(page.rect.height)
            if page_h <= 0:
                continue
            margin_set: Set[str] = set()
            for raw_b in page.get_text("blocks"):
                if len(raw_b) < 7 or raw_b[6] != 0:
                    continue
                y0, y1 = float(raw_b[1]), float(raw_b[3])
                in_top = (y0 / page_h) <= zone_ratio
                in_bottom = (y1 / page_h) >= (1.0 - zone_ratio)
                if not (in_top or in_bottom):
                    continue
                for raw_line in (raw_b[4] or "").splitlines():
                    norm = normalize_template_line(raw_line)
                    if not norm:
                        continue
                    margin_set.add(norm)
                    if len(norm) >= 3:
                        line_pages.setdefault(norm, set()).add(page_no)
            page_margin_lines[page_no] = margin_set

    threshold = max(2, int(total_pages * min_page_ratio + 0.9999))
    repeating = {norm for norm, pgs in line_pages.items() if len(pgs) >= threshold}

    remove_map: Dict[int, Set[str]] = {}
    for page_no, mset in page_margin_lines.items():
        to_rm = {ln for ln in mset if ln in repeating or _is_standalone_page_number(ln.replace("#", "1"))}
        if to_rm:
            remove_map[page_no] = to_rm
    return remove_map


def detect_header_footer_map_from_blocks(
    blocks: List[Dict[str, Any]],
    zone_ratio: float = 0.12,
    min_page_ratio: float = 0.40,
) -> Dict[int, Set[str]]:
    """Fallback detector from already-parsed blocks (used in unit tests without a PDF file)."""
    pages_seen = {int(b["page"]) for b in blocks if b.get("page") is not None}
    total_pages = len(pages_seen)
    if total_pages < 3:
        return {}

    has_bboxes = any(b.get("bbox") and b.get("page_height") for b in blocks)
    line_pages: Dict[str, Set[int]] = {}
    page_margin_lines: Dict[int, Set[str]] = {}

    if has_bboxes:
        for b in blocks:
            if b.get("page") is None:
                continue
            page_no = int(b["page"])
            bbox = b.get("bbox")
            page_h = b.get("page_height")
            if not (bbox and page_h and page_h > 0):
                continue
            _, y0, _, y1 = bbox
            if not ((y0 / page_h) <= zone_ratio or (y1 / page_h) >= (1.0 - zone_ratio)):
                continue
            for raw_line in (b.get("text") or "").splitlines():
                norm = normalize_template_line(raw_line)
                if norm:
                    page_margin_lines.setdefault(page_no, set()).add(norm)
                    if len(norm) >= 3:
                        line_pages.setdefault(norm, set()).add(page_no)
    else:
        by_page: Dict[int, List[str]] = {}
        for b in blocks:
            if b.get("page") is None:
                continue
            page_no = int(b["page"])
            for raw_line in (b.get("text") or "").splitlines():
                if raw_line.strip():
                    by_page.setdefault(page_no, []).append(raw_line)
        for page_no, lines in by_page.items():
            for raw_line in lines[:2] + lines[-2:]:
                norm = normalize_template_line(raw_line)
                if norm:
                    page_margin_lines.setdefault(page_no, set()).add(norm)
                    if len(norm) >= 3:
                        line_pages.setdefault(norm, set()).add(page_no)

    threshold = max(2, int(total_pages * min_page_ratio + 0.9999))
    repeating = {norm for norm, pgs in line_pages.items() if len(pgs) >= threshold}

    remove_map: Dict[int, Set[str]] = {}
    for page_no, mset in page_margin_lines.items():
        to_rm = {ln for ln in mset if ln in repeating or _is_standalone_page_number(ln.replace("#", "1"))}
        if to_rm:
            remove_map[page_no] = to_rm
    return remove_map


def _apply_header_footer_map(
    blocks: List[Dict[str, Any]],
    remove_map: Dict[int, Set[str]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Apply per-page normalized removal set uniformly across any parser's blocks."""
    if not remove_map:
        return [dict(b) for b in blocks], 0

    chars_removed = 0
    cleaned_blocks: List[Dict[str, Any]] = []

    for b in blocks:
        text = b.get("text") or ""
        page = b.get("page")
        if not text or page is None:
            cleaned_blocks.append(dict(b))
            continue

        targets = remove_map.get(int(page))
        if not targets:
            cleaned_blocks.append(dict(b))
            continue

        lines = text.splitlines()
        kept_lines: List[str] = []
        for line in lines:
            norm = normalize_template_line(line)
            if norm in targets or _is_standalone_page_number(line):
                chars_removed += len(line)
                continue
            if line.strip().startswith("|") and line.strip().endswith("|"):
                cells_joined = normalize_template_line(line.replace("|", " "))
                if cells_joined and cells_joined in targets:
                    chars_removed += len(line)
                    continue
            kept_lines.append(line)

        new_text = "\n".join(kept_lines).strip()
        if new_text:
            nb = dict(b)
            nb["text"] = new_text
            cleaned_blocks.append(nb)

    return cleaned_blocks, chars_removed


def _clean_pua_and_bullets(text: str, is_table: bool = False) -> Tuple[str, int]:
    orig_len = len(text)
    if not is_table:
        text = re.sub(
            rf"(?m)^[ \t]*[\uE000-\uF8FF{re.escape(BULLET_CHARS)}]+[ \t]*",
            "- ",
            text,
        )
    text = re.sub(r"[\uE000-\uF8FF]+", "", text)
    return text, max(0, orig_len - len(text))


def _fix_hyphenation(text: str, is_table: bool = False) -> Tuple[str, int]:
    if is_table:
        return text, 0
    orig_len = len(text)
    text = re.sub(
        r"([а-яёА-ЯЁa-zA-Z]{2,})-[ \t]*\n[ \t]*([а-яёa-z]{2,})",
        r"\1\2",
        text,
    )
    return text, max(0, orig_len - len(text))


def _normalize_whitespace(text: str, is_table: bool = False) -> Tuple[str, int]:
    orig_len = len(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if is_table:
        # Collapse alignment padding spaces inside Markdown table cells & separators
        out_lines = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                if re.match(r"^\|[\s:\-\|]+\|$", s):
                    cols = [c.strip() for c in s.strip("|").split("|")]
                    out_lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
                else:
                    cells = [re.sub(r"[ \t]{2,}", " ", c).strip() for c in s.strip("|").split("|")]
                    out_lines.append("| " + " | ".join(cells) + " |")
            else:
                out_lines.append(re.sub(r"[ \t]{2,}", " ", line).rstrip())
        text = "\n".join(out_lines).strip()
    else:
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
    return text, max(0, orig_len - len(text))


def _unicode_nfkc(text: str) -> Tuple[str, int]:
    orig_len = len(text)
    out = unicodedata.normalize("NFKC", text)
    return out, max(0, orig_len - len(out))


def normalize_mixed_script_text(
    text: str,
    brand_allowlist: Optional[List[str]] = None,
) -> Tuple[str, int, List[Tuple[str, str]]]:
    """Fix mixed Cyrillic/Latin homoglyphs in words of length >= 4.

    Skips uppercase acronyms <= 3 and words in brand_allowlist (case-insensitive).
    Returns (fixed_text, fixed_word_count, list_of_(before, after)_examples).
    """
    allow_lower = {b.lower() for b in (brand_allowlist if brand_allowlist is not None else DEFAULT_BRAND_ALLOWLIST)}
    fixed_count = 0
    examples: List[Tuple[str, str]] = []

    def _replace(match: re.Match) -> str:
        nonlocal fixed_count
        word = match.group(0)
        if len(word) < 4:
            return word
        if word.isupper() and len(word) <= 3:
            return word
        if word.lower() in allow_lower:
            return word

        cyr_n = len(_CYR_RE.findall(word))
        lat_n = len(_LAT_RE.findall(word))
        if cyr_n == 0 or lat_n == 0:
            return word

        if cyr_n >= lat_n:
            candidate = word.translate(LAT_TO_CYR)
        else:
            candidate = word.translate(CYR_TO_LAT)

        if candidate != word:
            fixed_count += 1
            examples.append((word, candidate))
        return candidate

    new_text = _LETTER_WORD_RE.sub(_replace, text)
    return new_text, fixed_count, examples


def clean_blocks(
    blocks: List[Dict[str, Any]],
    flags: Dict[str, Any] | None = None,
    page_remove_map: Optional[Dict[int, Set[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run configured cleaning pipeline on document blocks."""
    cfg = {**DEFAULT_CLEANING_FLAGS, **(flags or {})}
    stats: Dict[str, Any] = {
        "remove_headers_footers": 0,
        "clean_pua_and_bullets": 0,
        "fix_hyphenation": 0,
        "normalize_whitespace": 0,
        "unicode_nfkc": 0,
        "mixed_script_words_fixed": 0,
        "mixed_script_examples": [],
        "total_chars_removed": 0,
    }

    working = [dict(b) for b in blocks]

    if cfg.get("remove_headers_footers", True):
        rm_map = (
            page_remove_map
            if page_remove_map is not None
            else detect_header_footer_map_from_blocks(
                working,
                zone_ratio=float(cfg.get("header_footer_zone_ratio", 0.12)),
                min_page_ratio=float(cfg.get("header_footer_min_page_ratio", 0.40)),
            )
        )
        working, rem = _apply_header_footer_map(working, rm_map)
        stats["remove_headers_footers"] += rem

    allowlist = cfg.get("brand_allowlist", DEFAULT_BRAND_ALLOWLIST)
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

        if cfg.get("normalize_mixed_script", False):
            text, fixed_n, exs = normalize_mixed_script_text(text, brand_allowlist=allowlist)
            stats["mixed_script_words_fixed"] += fixed_n
            if len(stats["mixed_script_examples"]) < 50:
                stats["mixed_script_examples"].extend(exs[: 50 - len(stats["mixed_script_examples"])])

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
