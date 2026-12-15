"""Corpus inventory tool for rag_lab.

Reads corpus/manifest.csv, politely downloads listed URLs into corpus/raw/
(90s read timeout, up to 2 retries on transient errors, >=2s pause between
requests, no crawling or protection bypass), inspects PDFs with PyMuPDF and
pdfplumber (SHA-256, page count, text layer, garbled text detection, language,
strict >=2x2 non-empty table check), updates manifest.csv without erasing manual
edits, and writes reports/inventory_report.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote, urlsplit, urlunsplit

import pdfplumber
import pymupdf
import requests

USER_AGENT = (
    "rag-lab-academic-inventory/0.2 "
    "(Master thesis research on corporate RAG; polite single-URL fetcher)"
)

MANIFEST_COLUMNS = [
    "doc_id",
    "status",
    "parallel_group",
    "title",
    "source_org",
    "url",
    "language",
    "doc_type",
    "format",
    "pages",
    "license_note",
    "retrieved_date",
    "sha256",
    "text_extractable",
    "has_tables",
    "version_note",
    "access_role_sim",
    "notes",
]

KAZAKH_SPECIFIC_CHARS = set("әіңғүұқөһӘІҢҒҮҰҚӨҺ")

# Characters considered normal in Russian/English/Kazakh business & legal documents
ALLOWED_PUNCT_AND_SYMBOLS = set(
    ".,:;!?()[]{}/\\\"'`~@#$%^&*-_+=<>|№§«»—–…•·°©®™€$₸£¥"
)


@dataclass
class InspectionResult:
    doc_id: str
    title: str
    url: str
    fmt: str
    download_status: str = "skipped"
    http_status: Optional[int] = None
    error: str = ""
    local_path: Optional[Path] = None
    file_size_bytes: int = 0
    sha256: str = ""
    pages: Optional[int] = None
    paragraphs_count: Optional[int] = None
    docx_tables_strict: int = 0
    docx_tables_raw: int = 0
    pages_with_text: int = 0
    text_ratio: float = 0.0
    text_extractable: str = ""
    language: str = ""
    lang_stats: str = ""
    has_tables: str = "unknown"
    pymupdf_tables_strict: int = 0
    pymupdf_tables_raw: int = 0
    pdfplumber_tables_strict: int = 0
    pdfplumber_tables_raw: int = 0
    table_pages_sample: List[int] = field(default_factory=list)
    sample_snippet: str = ""
    garbled_text_layer: bool = False
    encoding_stats: str = ""
    retrieved_date: str = ""


def normalize_url(raw_url: str) -> str:
    """Percent-encode Cyrillic, spaces, and unsafe characters while keeping existing %XX."""
    parts = urlsplit(raw_url.strip())
    encoded_path = quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    encoded_query = quote(parts.query, safe="=&%:@!$'()*+,;/-._~")
    return urlunsplit((parts.scheme, parts.netloc, encoded_path, encoded_query, parts.fragment))


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_language(text: str) -> Tuple[str, str]:
    """Simple character-distribution language detector for ru / en / kk / mixed."""
    cyr_all = re.findall(r"[а-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]", text)
    kk_spec = [c for c in cyr_all if c in KAZAKH_SPECIFIC_CHARS]
    lat_all = re.findall(r"[a-zA-Z]", text)

    total = len(cyr_all) + len(lat_all)
    if total < 30:
        return "", f"letters={total} (too short)"

    cyr_ratio = len(cyr_all) / total
    lat_ratio = len(lat_all) / total
    kk_ratio_in_cyr = (len(kk_spec) / len(cyr_all)) if cyr_all else 0.0

    stats = (
        f"cyr={cyr_ratio:.0%}, lat={lat_ratio:.0%}, "
        f"kk_spec={len(kk_spec)} ({kk_ratio_in_cyr:.1%} of cyr)"
    )

    if cyr_ratio >= 0.20 and lat_ratio >= 0.20:
        return "mixed", stats
    if cyr_ratio >= 0.60:
        if len(kk_spec) >= 15 and kk_ratio_in_cyr >= 0.015:
            return "kk", stats
        return "ru", stats
    if lat_ratio >= 0.60:
        return "en", stats
    return "mixed", stats


def clean_snippet(text: str, max_len: int = 240) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) > max_len:
        return collapsed[:max_len] + "..."
    return collapsed


def analyze_text_quality(text: str) -> Tuple[bool, str]:
    """Detect garbled / broken-encoding PDF text layers."""
    non_ws = [ch for ch in text if not ch.isspace()]
    total = len(non_ws)
    if total < 50:
        return False, f"chars={total}"

    repl_count = sum(1 for ch in non_ws if ch == "\ufffd")
    pua_count = sum(1 for ch in non_ws if 0xE000 <= ord(ch) <= 0xF8FF)
    ctrl_count = sum(1 for ch in non_ws if ord(ch) < 32)
    # Latin-1 Supplement (0x00C0..0x00FF) often appears when Win-1251 Cyrillic is mis-decoded
    latin1_supp = sum(1 for ch in non_ws if 0x00C0 <= ord(ch) <= 0x00FF)

    alpha_std = 0
    weird_count = 0
    for ch in non_ws:
        code = ord(ch)
        is_cyr = (0x0400 <= code <= 0x04FF)
        is_lat = (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A)
        is_dig = (0x0030 <= code <= 0x0039)
        if is_cyr or is_lat:
            alpha_std += 1
        elif is_dig or ch in ALLOWED_PUNCT_AND_SYMBOLS:
            pass
        else:
            weird_count += 1

    garbage_ratio = weird_count / total
    alpha_ratio = alpha_std / total
    latin1_ratio = latin1_supp / total

    # Garbled if:
    # - >5% non-standard/garbage glyphs (including PUA, replacement, control, broken font maps)
    # - OR >3% Latin-1 supplement mojibake
    # - OR standard Cyrillic/Latin letters are <45% of non-whitespace text
    is_garbled = (
        garbage_ratio >= 0.05
        or latin1_ratio >= 0.03
        or (total >= 200 and alpha_ratio < 0.45)
    )

    stats = (
        f"alpha={alpha_ratio:.1%}, weird={garbage_ratio:.1%}, "
        f"pua={pua_count}, repl={repl_count}, ctrl={ctrl_count}, latin1_supp={latin1_supp}"
    )
    return is_garbled, stats


def is_valid_table(grid: Optional[List[List[Optional[str]]]]) -> bool:
    """Strict table check: >=2 non-empty rows, >=2 non-empty cols, >=3 non-empty cells."""
    if not grid:
        return False

    non_empty_rows = 0
    non_empty_cols = set()
    non_empty_cells = 0

    for row in grid:
        if not row:
            continue
        row_has_content = False
        for col_idx, cell in enumerate(row):
            if cell is not None and str(cell).strip():
                row_has_content = True
                non_empty_cols.add(col_idx)
                non_empty_cells += 1
        if row_has_content:
            non_empty_rows += 1

    return non_empty_rows >= 2 and len(non_empty_cols) >= 2 and non_empty_cells >= 3


def download_file(
    session: requests.Session,
    url: str,
    dest_path: Path,
    expected_format: str,
    connect_timeout: int = 15,
    read_timeout: int = 90,
    retries: int = 2,
    retry_pause: float = 3.0,
) -> Tuple[str, Optional[int], str]:
    """Download a single URL politely with retries on transient errors.

    Does NOT bypass 403/404 or anti-bot protections.
    """
    norm_url = normalize_url(url)
    last_err = ""
    last_code: Optional[int] = None

    for attempt in range(retries + 1):
        if attempt > 0:
            time.sleep(retry_pause)
        try:
            resp = session.get(
                norm_url,
                timeout=(connect_timeout, read_timeout),
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            last_err = f"Network/request error (attempt {attempt + 1}/{retries + 1}): {exc}"
            last_code = None
            continue

        last_code = resp.status_code
        if resp.status_code in (401, 403, 404, 410):
            # Do not retry or bypass access denial / missing resource
            return "error", resp.status_code, f"HTTP {resp.status_code} ({resp.reason})"

        if resp.status_code != 200:
            last_err = f"HTTP {resp.status_code} ({resp.reason}) (attempt {attempt + 1}/{retries + 1})"
            if 500 <= resp.status_code < 600 or resp.status_code == 429:
                continue
            return "error", resp.status_code, last_err

        content = resp.content
        if not content:
            last_err = "Empty response body"
            continue

        if expected_format.lower() == "pdf" and not content.lstrip()[:5].startswith(b"%PDF-"):
            ctype = resp.headers.get("Content-Type", "unknown")
            return (
                "error",
                resp.status_code,
                f"Response is not a valid PDF (Content-Type: {ctype}, first bytes: {content[:40]!r})",
            )
        if expected_format.lower() == "docx" and not content[:2] == b"PK":
            ctype = resp.headers.get("Content-Type", "unknown")
            return (
                "error",
                resp.status_code,
                f"Response is not a valid DOCX/ZIP (Content-Type: {ctype}, first bytes: {content[:40]!r})",
            )

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(content)
        return "downloaded", resp.status_code, ""

    return "error", last_code, last_err or "Download failed after retries"


def inspect_pdf(path: Path, res: InspectionResult) -> None:
    """Inspect a local PDF with PyMuPDF and pdfplumber."""
    res.file_size_bytes = path.stat().st_size
    res.sha256 = compute_sha256(path)

    all_text_parts: List[str] = []
    pages_with_text = 0
    pymupdf_raw = 0
    pymupdf_strict = 0
    strict_pages: List[int] = []

    with pymupdf.open(path) as doc:
        res.pages = len(doc)
        for idx, page in enumerate(doc):
            txt = page.get_text("text") or ""
            stripped = re.sub(r"\s+", "", txt)
            if len(stripped) >= 50:
                pages_with_text += 1
            if txt.strip():
                all_text_parts.append(txt)

            try:
                tf = page.find_tables()
                if tf and tf.tables:
                    pymupdf_raw += len(tf.tables)
                    for tbl in tf.tables:
                        grid = tbl.extract()
                        if is_valid_table(grid):
                            pymupdf_strict += 1
                            strict_pages.append(idx + 1)
            except Exception:
                pass

    res.pages_with_text = pages_with_text
    if res.pages and res.pages > 0:
        res.text_ratio = pages_with_text / res.pages
        if res.text_ratio >= 0.85:
            res.text_extractable = "digital"
        elif res.text_ratio <= 0.15:
            res.text_extractable = "scan"
        else:
            res.text_extractable = "mixed"
    else:
        res.text_extractable = "scan"

    full_text = "\n".join(all_text_parts)
    is_garbled, enc_stats = analyze_text_quality(full_text)
    res.garbled_text_layer = is_garbled and pages_with_text > 0
    res.encoding_stats = enc_stats

    lang, lang_stats = detect_language(full_text)
    res.language = lang
    res.lang_stats = lang_stats
    res.sample_snippet = clean_snippet(full_text)
    res.pymupdf_tables_raw = pymupdf_raw
    res.pymupdf_tables_strict = pymupdf_strict

    # Cross-check tables with pdfplumber (all pages if <= 60, else first 30 + last 10)
    plumber_raw = 0
    plumber_strict = 0
    plumber_strict_pages: List[int] = []
    try:
        with pdfplumber.open(path) as pdf:
            total_p = len(pdf.pages)
            if total_p <= 60:
                indices = list(range(total_p))
            else:
                indices = list(range(30)) + list(range(total_p - 10, total_p))
            for i in indices:
                found = pdf.pages[i].find_tables()
                if found:
                    plumber_raw += len(found)
                    for tbl in found:
                        grid = tbl.extract()
                        if is_valid_table(grid):
                            plumber_strict += 1
                            plumber_strict_pages.append(i + 1)
    except Exception as exc:
        res.error = (res.error + "; " if res.error else "") + f"pdfplumber warning: {exc}"

    res.pdfplumber_tables_raw = plumber_raw
    res.pdfplumber_tables_strict = plumber_strict
    res.table_pages_sample = sorted(set(strict_pages) | set(plumber_strict_pages))[:10]

    if res.text_extractable == "scan" and pymupdf_strict == 0 and plumber_strict == 0:
        res.has_tables = "unknown"
    elif pymupdf_strict > 0 or plumber_strict > 0:
        res.has_tables = "yes"
    else:
        res.has_tables = "no"


def inspect_docx(path: Path, res: InspectionResult) -> None:
    """Inspect a local DOCX with python-docx (paragraphs, tables, language)."""
    from docx import Document  # type: ignore

    res.file_size_bytes = path.stat().st_size
    res.sha256 = compute_sha256(path)

    doc = Document(str(path))
    para_texts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    res.paragraphs_count = len(para_texts)
    res.pages = None
    res.text_extractable = "digital"

    table_texts: List[str] = []
    raw_tables = len(doc.tables)
    strict_tables = 0
    for tbl in doc.tables:
        grid = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
        if is_valid_table(grid):
            strict_tables += 1
        for r in grid:
            row_txt = " ".join(c for c in r if c)
            if row_txt:
                table_texts.append(row_txt)

    res.docx_tables_raw = raw_tables
    res.docx_tables_strict = strict_tables
    res.has_tables = "yes" if strict_tables > 0 else "no"

    full_text = "\n".join(para_texts + table_texts)
    is_garbled, enc_stats = analyze_text_quality(full_text)
    res.garbled_text_layer = is_garbled
    res.encoding_stats = enc_stats

    lang, lang_stats = detect_language(full_text)
    res.language = lang
    res.lang_stats = lang_stats
    res.sample_snippet = clean_snippet(full_text)


def merge_note(existing: str, tag: str) -> str:
    existing = (existing or "").strip()
    if tag in existing:
        return existing
    if not existing:
        return tag
    return f"{existing}; {tag}"


def write_report(report_path: Path, results: List[InspectionResult]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()

    lines: List[str] = [
        "# Отчёт инвентаризации корпуса (`rag_lab`)",
        "",
        f"- **Дата запуска:** {today}",
        f"- **Документов в манифесте:** {len(results)}",
        f"- **Успешно обработано локально:** {sum(1 for r in results if r.local_path is not None)}",
        f"- **Ошибок скачивания:** {sum(1 for r in results if r.download_status == 'error')}",
        f"- **Документов с garbled_text_layer:** {sum(1 for r in results if r.garbled_text_layer)}",
        "",
        "## Сводная таблица",
        "",
        "| doc_id | Статус | Страниц | Текстовый слой | Язык | has_tables | PyMuPDF (strict/raw) | pdfplumber (strict/raw) | Проблемы / Ошибка |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]

    for r in results:
        if r.fmt == "docx" and r.paragraphs_count is not None:
            pages_str = f"— ({r.paragraphs_count} абз.)"
            text_str = "digital (docx)"
            pm_str = f"docx: {r.docx_tables_strict} / {r.docx_tables_raw}"
            pp_str = "—"
        else:
            pages_str = str(r.pages) if r.pages is not None else "—"
            if r.pages:
                text_str = f"{r.text_extractable} ({r.pages_with_text}/{r.pages}, {r.text_ratio:.0%})"
            else:
                text_str = r.text_extractable or "—"
            pm_str = f"{r.pymupdf_tables_strict} / {r.pymupdf_tables_raw}" if r.local_path else "—"
            pp_str = f"{r.pdfplumber_tables_strict} / {r.pdfplumber_tables_raw}" if r.local_path else "—"
        lang_str = r.language or "—"
        has_tbl_str = r.has_tables if r.local_path else "—"

        issues = []
        if r.garbled_text_layer:
            issues.append("garbled_text_layer: yes")
        if r.error:
            issues.append(r.error.replace("|", "\\|"))
        issue_str = "; ".join(issues) if issues else "—"

        status_str = (
            f"{r.download_status} (HTTP {r.http_status})"
            if r.http_status is not None
            else r.download_status
        )
        lines.append(
            f"| `{r.doc_id}` | {status_str} | {pages_str} | {text_str} | {lang_str} | {has_tbl_str} | {pm_str} | {pp_str} | {issue_str} |"
        )

    lines.extend(["", "## Детали по документам", ""])
    for r in results:
        lines.append(f"### `{r.doc_id}` — {r.title}")
        lines.append(f"- **URL:** {r.url}")
        lines.append(
            f"- **Статус:** {r.download_status}"
            + (f" (HTTP {r.http_status})" if r.http_status else "")
        )
        if r.error:
            lines.append(f"- **Ошибка:** {r.error}")
        if r.local_path:
            lines.append(f"- **Размер:** {r.file_size_bytes / 1024:.1f} KB | **SHA-256:** `{r.sha256}`")
            lines.append(f"- **Язык (эвристика):** `{r.language or 'unknown'}` ({r.lang_stats})")
            lines.append(
                f"- **Качество текста:** `garbled_text_layer={'yes' if r.garbled_text_layer else 'no'}` ({r.encoding_stats})"
            )
            lines.append(
                f"- **Таблицы:** `has_tables={r.has_tables}` | "
                f"PyMuPDF: {r.pymupdf_tables_strict} strict ({r.pymupdf_tables_raw} raw) | "
                f"pdfplumber: {r.pdfplumber_tables_strict} strict ({r.pdfplumber_tables_raw} raw)"
                + (f" | примеры страниц: {r.table_pages_sample}" if r.table_pages_sample else "")
            )
            if r.sample_snippet:
                lines.append(f"- **Фрагмент извлечённого текста:** `{r.sample_snippet}`")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory corpus documents from manifest.csv")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "corpus" / "manifest.csv",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "corpus" / "raw",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "reports" / "inventory_report.md",
    )
    parser.add_argument("--delay", type=float, default=2.2, help="Pause between HTTP requests in seconds (>=2.0)")
    parser.add_argument("--force", action="store_true", help="Re-download existing files even if sha256 matches")
    parser.add_argument("--retry-failed", action="store_true", help="Retry rows marked status=failed_download")
    args = parser.parse_args()

    delay = max(2.0, args.delay)

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows: List[Dict[str, str]] = list(reader)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    results: List[InspectionResult] = []
    http_requests_made = 0
    today_iso = date.today().isoformat()

    for idx, row in enumerate(rows, start=1):
        doc_id = (row.get("doc_id") or "").strip()
        row_status = (row.get("status") or "active").strip().lower()
        title = (row.get("title") or "").strip()
        url = (row.get("url") or "").strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        existing_sha = (row.get("sha256") or "").strip().lower()

        res = InspectionResult(doc_id=doc_id, title=title, url=url, fmt=fmt)
        if not doc_id:
            res.download_status = "error"
            res.error = "Missing doc_id"
            results.append(res)
            continue

        if row_status == "excluded":
            res.download_status = "excluded"
            res.error = (row.get("notes") or "excluded").strip()
            results.append(res)
            continue

        dest_path = args.raw_dir / f"{doc_id}.{fmt}"
        print(f"[{idx}/{len(rows)}] Processing {doc_id}...", flush=True)

        use_local = False
        is_manual_pickup = False
        if dest_path.exists() and not args.force:
            local_sha = compute_sha256(dest_path)
            if not existing_sha:
                # File was placed in corpus/raw/<doc_id>.<fmt> manually
                use_local = True
                is_manual_pickup = True
            elif local_sha == existing_sha:
                use_local = True

        if use_local:
            res.download_status = "manual" if is_manual_pickup else "cached"
            res.local_path = dest_path
            res.retrieved_date = (row.get("retrieved_date") or "").strip() or today_iso
        elif row_status == "failed_download" and not args.retry_failed and not args.force:
            res.download_status = "failed_download"
            res.error = (row.get("notes") or "previous download failed").strip()
            results.append(res)
            continue
        elif url:
            if http_requests_made > 0:
                time.sleep(delay)
            status, code, err = download_file(
                session, url, dest_path, fmt, connect_timeout=15, read_timeout=90, retries=2
            )
            http_requests_made += 1
            res.download_status = status
            res.http_status = code
            res.error = err
            if status == "downloaded":
                res.local_path = dest_path
                res.retrieved_date = today_iso
                row["status"] = "active"
            else:
                row["status"] = "failed_download"
        else:
            res.download_status = "no_url"
            res.error = "No URL and no local file"
            row["status"] = "failed_download"

        if res.local_path and fmt == "pdf":
            try:
                inspect_pdf(res.local_path, res)
            except Exception as exc:
                res.error = (res.error + "; " if res.error else "") + f"PDF inspection error: {exc}"
        elif res.local_path and fmt == "docx":
            try:
                inspect_docx(res.local_path, res)
            except Exception as exc:
                res.error = (res.error + "; " if res.error else "") + f"DOCX inspection error: {exc}"
        elif res.local_path:
            res.file_size_bytes = res.local_path.stat().st_size
            res.sha256 = compute_sha256(res.local_path)

        # Update manifest row WITHOUT erasing manual edits
        if res.local_path:
            row["status"] = "active"
            if res.download_status in ("downloaded", "manual") or not (row.get("retrieved_date") or "").strip():
                row["retrieved_date"] = res.retrieved_date
            if res.sha256:
                row["sha256"] = res.sha256
            if res.pages is not None:
                row["pages"] = str(res.pages)
            if res.text_extractable:
                row["text_extractable"] = res.text_extractable
            if res.has_tables:
                row["has_tables"] = res.has_tables
            if res.language and not res.garbled_text_layer:
                row["language"] = res.language
            if is_manual_pickup:
                row["notes"] = merge_note(row.get("notes", ""), "manual download")
            if res.garbled_text_layer:
                row["notes"] = merge_note(row.get("notes", ""), "garbled_text_layer: yes")

        results.append(res)

    with args.manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})

    write_report(args.report, results)
    print(f"Inventory complete. Updated {args.manifest} and wrote {args.report}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
