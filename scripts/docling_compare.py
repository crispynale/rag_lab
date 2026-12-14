"""Benchmark and compare Docling vs PyMuPDF vs pdfplumber on 3 target PDFs.

Run using `.venv-docling`:
    .venv-docling\\Scripts\\python.exe scripts\\docling_compare.py
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
import psutil
import pymupdf
from docling.document_converter import DocumentConverter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "corpus" / "raw"
OUT_DIR = ROOT / "reports" / "docling_samples"

TARGETS: List[Tuple[str, Optional[List[int]]]] = [
    ("sk_corp_gov_code_2026", [18]),
    ("kase_kegc_corp_gov_code", [4, 5]),
    ("nnc_anticorruption_ru", None),  # all pages
]


class PeakMemorySampler:
    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self.peak_rss = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self.proc.memory_info().rss
                if rss > self.peak_rss:
                    self.peak_rss = rss
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "PeakMemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def extract_pymupdf_pages(pdf_path: Path, pages: Optional[List[int]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        target_pages = pages if pages else list(range(1, total_pages + 1))
        page_texts: Dict[int, str] = {}
        page_tables: Dict[int, List[List[List[Optional[str]]]]] = {}
        for p in target_pages:
            if 1 <= p <= total_pages:
                pg = doc[p - 1]
                page_texts[p] = (pg.get_text("text") or "").strip()
                tf = pg.find_tables()
                page_tables[p] = [t.extract() for t in tf.tables] if (tf and tf.tables) else []
    elapsed = time.perf_counter() - t0
    return {
        "total_pages": total_pages,
        "target_pages": target_pages,
        "elapsed_s": round(elapsed, 3),
        "texts": page_texts,
        "tables": page_tables,
    }


def extract_pdfplumber_pages(pdf_path: Path, pages: Optional[List[int]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        target_pages = pages if pages else list(range(1, total_pages + 1))
        page_texts: Dict[int, str] = {}
        page_tables: Dict[int, List[List[List[Optional[str]]]]] = {}
        for p in target_pages:
            if 1 <= p <= total_pages:
                pg = pdf.pages[p - 1]
                page_texts[p] = (pg.extract_text() or "").strip()
                page_tables[p] = pg.extract_tables() or []
    elapsed = time.perf_counter() - t0
    return {
        "total_pages": total_pages,
        "target_pages": target_pages,
        "elapsed_s": round(elapsed, 3),
        "texts": page_texts,
        "tables": page_tables,
    }


def run_docling(converter: DocumentConverter, pdf_path: Path, doc_id: str, pages: Optional[List[int]]) -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    t0 = time.perf_counter()
    with PeakMemorySampler() as sampler:
        conv_res = converter.convert(str(pdf_path))
    elapsed = time.perf_counter() - t0
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = sampler.peak_rss / (1024 * 1024)

    doc = conv_res.document
    full_md = doc.export_to_markdown()
    out_md_path = OUT_DIR / f"{doc_id}.md"
    out_md_path.write_text(full_md, encoding="utf-8")

    # Collect tables, including which page each table came from
    all_tables = getattr(doc, "tables", []) or []
    tables_info = []
    for idx, tbl in enumerate(all_tables):
        prov = getattr(tbl, "prov", []) or []
        page_nums = sorted({getattr(p, "page_no", None) for p in prov if getattr(p, "page_no", None) is not None})
        try:
            md_tbl = tbl.export_to_markdown(doc=doc)
        except TypeError:
            md_tbl = tbl.export_to_markdown()
        tables_info.append({
            "index": idx,
            "pages": page_nums,
            "markdown": md_tbl,
        })

    # If specific pages were requested, also extract tables/markdown preview for those pages
    if pages:
        target_tables = [t for t in tables_info if any(p in pages for p in t["pages"])]
    else:
        target_tables = tables_info

    return {
        "elapsed_s": round(elapsed, 2),
        "rss_before_mb": round(rss_before_mb, 1),
        "rss_after_mb": round(rss_after_mb, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "full_md_chars": len(full_md),
        "full_md_path": str(out_md_path),
        "total_tables": len(tables_info),
        "target_tables": target_tables,
        "md_preview": full_md[:1200],
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    converter = DocumentConverter()
    summary: Dict[str, Any] = {}

    for doc_id, pages in TARGETS:
        pdf_path = RAW_DIR / f"{doc_id}.pdf"
        if not pdf_path.exists():
            print(f"[SKIP] {doc_id}: {pdf_path} not found", flush=True)
            summary[doc_id] = {"status": "missing"}
            continue

        print(f"[RUN] {doc_id} (focus pages={pages or 'all'})...", flush=True)
        pm = extract_pymupdf_pages(pdf_path, pages)
        pp = extract_pdfplumber_pages(pdf_path, pages)
        dl = run_docling(converter, pdf_path, doc_id, pages)
        summary[doc_id] = {
            "status": "ok",
            "focus_pages": pages,
            "pymupdf": pm,
            "pdfplumber": pp,
            "docling": dl,
        }
        print(
            f"[DONE] {doc_id}: docling={dl['elapsed_s']}s peak_rss={dl['peak_rss_mb']}MB "
            f"tables={dl['total_tables']} (focus={len(dl['target_tables'])})",
            flush=True,
        )

    summary_path = OUT_DIR / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved comparison summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
