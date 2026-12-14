"""Corpus inventory tool for rag_lab.

Reads corpus/manifest.csv, politely downloads listed URLs into corpus/raw/,
inspects PDFs (SHA-256, page count, text layer, language, table heuristics),
updates manifest.csv without overwriting manual columns, and writes
reports/inventory_report.md.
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

import pymupdf
import pdfplumber
import requests

USER_AGENT = (
    "rag-lab-academic-inventory/0.1 "
    "(Master thesis research on corporate RAG; polite single-URL fetcher)"
)

MANIFEST_COLUMNS = [
    "doc_id",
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
    pages_with_text: int = 0
    text_ratio: float = 0.0
    text_extractable: str = ""
    language: str = ""
    lang_stats: str = ""
    has_tables: str = "unknown"
    pymupdf_tables: int = 0
    pdfplumber_tables: int = 0
    table_pages_sample: List[int] = field(default_factory=list)
    sample_snippet: str = ""
    encoding_warning: str = ""
    retrieved_date: str = ""


def normalize_url(raw_url: str) -> str:
    """Percent-encode non-ASCII characters and spaces in URL path/query."""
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


def check_text_quality(text: str) -> str:
    if not text:
        return ""
    repl_count = text.count("\ufffd")
    pua_count = sum(1 for ch in text if 0xE000 <= ord(ch) <= 0xF8FF)
    warnings = []
    if repl_count > 5:
        warnings.append(f"replacement_chars={repl_count}")
    if pua_count > 5:
        warnings.append(f"private_use_glyphs={pua_count}")
    return ", ".join(warnings)


def download_file(
    session: requests.Session,
    url: str,
    dest_path: Path,
    expected_format: str,
    timeout: int = 30,
) -> Tuple[str, Optional[int], str]:
    """Download a single URL politely. Does not bypass 403/404 or protections."""
    norm_url = normalize_url(url)
    try:
        resp = session.get(norm_url, timeout=timeout, allow_redirects=True)
    except requests.RequestException as exc:
        return "error", None, f"Network/request error: {exc}"

    if resp.status_code != 200:
        return (
            "error",
            resp.status_code,
            f"HTTP {resp.status_code} ({resp.reason})",
        )

    content = resp.content
    if not content:
        return "error", resp.status_code, "Empty response body"

    if expected_format.lower() == "pdf" and not content.lstrip()[:5].startswith(b"%PDF-"):
        ctype = resp.headers.get("Content-Type", "unknown")
        return (
            "error",
            resp.status_code,
            f"Response is not a valid PDF (Content-Type: {ctype}, first bytes: {content[:40]!r})",
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(content)
    return "downloaded", resp.status_code, ""


def inspect_pdf(path: Path, res: InspectionResult) -> None:
    """Inspect a local PDF with PyMuPDF and pdfplumber."""
    res.file_size_bytes = path.stat().st_size
    res.sha256 = compute_sha256(path)

    all_text_parts: List[str] = []
    pages_with_text = 0
    pymupdf_table_count = 0
    table_pages: List[int] = []

    with pymupdf.open(path) as doc:
        res.pages = len(doc)
        for idx, page in enumerate(doc):
            txt = page.get_text("text") or ""
            stripped = re.sub(r"\s+", "", txt)
            if len(stripped) >= 50:
                pages_with_text += 1
            if txt.strip():
                all_text_parts.append(txt)

            # Fast PyMuPDF table detection
            try:
                tf = page.find_tables()
                if tf and tf.tables:
                    pymupdf_table_count += len(tf.tables)
                    table_pages.append(idx + 1)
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
    lang, lang_stats = detect_language(full_text)
    res.language = lang
    res.lang_stats = lang_stats
    res.sample_snippet = clean_snippet(full_text)
    res.encoding_warning = check_text_quality(full_text)
    res.pymupdf_tables = pymupdf_table_count

    # Cross-check tables with pdfplumber (all pages if <= 60, else first 30 + last 10)
    plumber_tables = 0
    plumber_pages: List[int] = []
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
                    plumber_tables += len(found)
                    plumber_pages.append(i + 1)
    except Exception as exc:
        res.error = (res.error + "; " if res.error else "") + f"pdfplumber warning: {exc}"

    res.pdfplumber_tables = plumber_tables
    merged_pages = sorted(set(table_pages) | set(plumber_pages))
    res.table_pages_sample = merged_pages[:10]

    if res.text_extractable == "scan" and pymupdf_table_count == 0 and plumber_tables == 0:
        res.has_tables = "unknown"
    elif pymupdf_table_count > 0 or plumber_tables > 0:
        res.has_tables = "yes"
    else:
        res.has_tables = "no"


def run_docling_comparison(sample_path: Path, sample_doc_id: str) -> str:
    """Optional Docling check on a single PDF to compare table extraction."""
    try:
        from docling.document_converter import DocumentConverter  # type: ignore
    except ImportError:
        return (
            "Docling не установлен в текущем `.venv` (опциональная зависимость). "
            "Чтобы запустить сравнение, установите `pip install docling` и запустите "
            "`python scripts/inventory.py --docling-sample`."
        )

    t0 = time.perf_counter()
    converter = DocumentConverter()
    conv_res = converter.convert(str(sample_path))
    elapsed = time.perf_counter() - t0
    doc = conv_res.document
    tables = getattr(doc, "tables", []) or []
    lines = [
        f"- **Документ:** `{sample_doc_id}` (`{sample_path.name}`)",
        f"- **Время конвертации Docling:** {elapsed:.1f} с",
        f"- **Найдено таблиц Docling:** {len(tables)}",
    ]
    if tables:
        try:
            first_md = tables[0].export_to_markdown()
            preview = "\n".join(first_md.splitlines()[:8])
            lines.append("- **Фрагмент первой таблицы (Markdown):**\n```markdown\n" + preview + "\n```")
        except Exception as exc:
            lines.append(f"- Не удалось экспортировать первую таблицу в Markdown: `{exc}`")
    return "\n".join(lines)


def write_report(
    report_path: Path,
    results: List[InspectionResult],
    docling_section: Optional[str] = None,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()

    lines: List[str] = [
        "# Отчёт инвентаризации корпуса (`rag_lab`)",
        "",
        f"- **Дата запуска:** {today}",
        f"- **Документов в манифесте:** {len(results)}",
        f"- **Успешно обработано локально:** {sum(1 for r in results if r.local_path is not None)}",
        f"- **Ошибок скачивания:** {sum(1 for r in results if r.download_status == 'error')}",
        "",
        "## Сводная таблица",
        "",
        "| doc_id | Статус | Страниц | Текстовый слой | Язык | Таблицы (PyMuPDF / pdfplumber) | Размер (KB) | Ошибка |",
        "|---|---|---:|---|---|---|---:|---|",
    ]

    for r in results:
        pages_str = str(r.pages) if r.pages is not None else "—"
        if r.pages:
            text_str = f"{r.text_extractable} ({r.pages_with_text}/{r.pages}, {r.text_ratio:.0%})"
        else:
            text_str = r.text_extractable or "—"
        lang_str = r.language or "—"
        tables_str = (
            f"{r.has_tables} ({r.pymupdf_tables} / {r.pdfplumber_tables})"
            if r.local_path
            else "—"
        )
        size_kb = f"{r.file_size_bytes / 1024:.1f}" if r.file_size_bytes else "—"
        err_str = r.error.replace("|", "\\|") if r.error else "—"
        status_str = (
            f"{r.download_status} (HTTP {r.http_status})"
            if r.http_status is not None
            else r.download_status
        )
        lines.append(
            f"| `{r.doc_id}` | {status_str} | {pages_str} | {text_str} | {lang_str} | {tables_str} | {size_kb} | {err_str} |"
        )

    lines.extend(["", "## Детали по документам", ""])
    for r in results:
        lines.append(f"### `{r.doc_id}` — {r.title}")
        lines.append(f"- **URL:** {r.url}")
        lines.append(f"- **Статус:** {r.download_status}" + (f" (HTTP {r.http_status})" if r.http_status else ""))
        if r.error:
            lines.append(f"- **Ошибка:** {r.error}")
        if r.local_path:
            lines.append(f"- **SHA-256:** `{r.sha256}`")
            lines.append(f"- **Язык (эвристика):** `{r.language or 'unknown'}` ({r.lang_stats})")
            lines.append(
                f"- **Таблицы:** `{r.has_tables}` "
                f"(PyMuPDF: {r.pymupdf_tables}, pdfplumber: {r.pdfplumber_tables}"
                + (f", примеры страниц: {r.table_pages_sample}" if r.table_pages_sample else "")
                + ")"
            )
            if r.encoding_warning:
                lines.append(f"- **Предупреждение по кодировке:** {r.encoding_warning}")
            if r.sample_snippet:
                lines.append(f"- **Фрагмент извлечённого текста:** `{r.sample_snippet}`")
        lines.append("")

    if docling_section:
        lines.extend(["## Опциональное сравнение с Docling", "", docling_section, ""])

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
    parser.add_argument("--delay", type=float, default=2.5, help="Pause between HTTP requests in seconds (>=2.0)")
    parser.add_argument("--force-download", action="store_true", help="Re-download existing files")
    parser.add_argument("--docling-sample", action="store_true", help="Run optional Docling comparison on first digital PDF")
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

    for row in rows:
        doc_id = (row.get("doc_id") or "").strip()
        title = (row.get("title") or "").strip()
        url = (row.get("url") or "").strip()
        fmt = (row.get("format") or "pdf").strip().lower()

        res = InspectionResult(doc_id=doc_id, title=title, url=url, fmt=fmt)
        if not doc_id:
            res.download_status = "error"
            res.error = "Missing doc_id"
            results.append(res)
            continue

        dest_path = args.raw_dir / f"{doc_id}.{fmt}"

        if dest_path.exists() and not args.force_download:
            res.download_status = "cached"
            res.local_path = dest_path
            res.retrieved_date = (row.get("retrieved_date") or "").strip() or today_iso
        elif url:
            if http_requests_made > 0:
                time.sleep(delay)
            status, code, err = download_file(session, url, dest_path, fmt)
            http_requests_made += 1
            res.download_status = status
            res.http_status = code
            res.error = err
            if status == "downloaded":
                res.local_path = dest_path
                res.retrieved_date = today_iso
        else:
            res.download_status = "no_url"
            res.error = "No URL and no local file"

        if res.local_path and fmt == "pdf":
            try:
                inspect_pdf(res.local_path, res)
            except Exception as exc:
                res.error = (res.error + "; " if res.error else "") + f"PDF inspection error: {exc}"
        elif res.local_path:
            res.file_size_bytes = res.local_path.stat().st_size
            res.sha256 = compute_sha256(res.local_path)

        # Update manifest row WITHOUT erasing manual fields
        if res.local_path:
            if res.retrieved_date and not (row.get("retrieved_date") or "").strip():
                row["retrieved_date"] = res.retrieved_date
            elif res.download_status == "downloaded":
                row["retrieved_date"] = res.retrieved_date
            if res.sha256:
                row["sha256"] = res.sha256
            if res.pages is not None:
                row["pages"] = str(res.pages)
            if res.text_extractable:
                row["text_extractable"] = res.text_extractable
            if res.has_tables:
                row["has_tables"] = res.has_tables
            if res.language and not (row.get("language") or "").strip():
                row["language"] = res.language

        results.append(res)

    # Write updated manifest.csv preserving column order
    with args.manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in MANIFEST_COLUMNS})

    docling_section = None
    if args.docling_sample:
        sample = next((r for r in results if r.local_path and r.text_extractable == "digital"), None)
        if sample and sample.local_path:
            docling_section = run_docling_comparison(sample.local_path, sample.doc_id)
        else:
            docling_section = "Нет подходящего цифрового PDF для сравнения с Docling."

    write_report(args.report, results, docling_section=docling_section)
    print(f"Inventory complete. Updated {args.manifest} and wrote {args.report}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
