"""Document parsers returning a unified list of blocks.

Unified block schema:
    {
        "doc_id": str,
        "page": int,                 # 1-based page number
        "text": str,
        "block_type": str,           # "paragraph" | "heading" | "table" | "other"
        "heading_path": list[str],   # [] if parser does not extract headings
        "bbox": tuple | None,        # optional (x0, y0, x1, y1) for margin cleaning
        "page_height": float | None, # optional page height for margin cleaning
    }
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf


def _grid_to_markdown(grid: List[List[Optional[str]]]) -> str:
    """Convert a 2D cell grid to a clean Markdown table."""
    if not grid:
        return ""
    cleaned_rows: List[List[str]] = []
    max_cols = 0
    for row in grid:
        if not row:
            continue
        cells = [re.sub(r"\s+", " ", (c or "")).strip().replace("|", "\\|") for c in row]
        if any(cells):
            cleaned_rows.append(cells)
            max_cols = max(max_cols, len(cells))

    if len(cleaned_rows) < 2 or max_cols < 2:
        return ""

    norm_rows = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep] + body)


def _rect_overlap_ratio(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    return inter / area_a


def parse_pymupdf_text(pdf_path: Path, doc_id: str) -> List[Dict[str, Any]]:
    """Parse PDF page blocks via PyMuPDF, preserving strict tables as Markdown."""
    blocks: List[Dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            page_h = float(page.rect.height)
            table_bboxes: List[Tuple[float, float, float, float]] = []
            page_items: List[Tuple[float, Dict[str, Any]]] = []

            try:
                tf = page.find_tables()
                if tf and tf.tables:
                    for tbl in tf.tables:
                        grid = tbl.extract()
                        md = _grid_to_markdown(grid)
                        if md:
                            tb = tuple(float(v) for v in tbl.bbox)
                            table_bboxes.append(tb)
                            page_items.append(
                                (
                                    tb[1],
                                    {
                                        "doc_id": doc_id,
                                        "page": page_idx,
                                        "text": md,
                                        "block_type": "table",
                                        "heading_path": [],
                                        "bbox": tb,
                                        "page_height": page_h,
                                    },
                                )
                            )
            except Exception:
                pass

            for raw_b in page.get_text("blocks"):
                if len(raw_b) < 7 or raw_b[6] != 0:
                    continue  # skip image blocks
                bbox = (float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]))
                txt = (raw_b[4] or "").strip()
                if not txt:
                    continue
                # Avoid duplicating text already captured in a table block
                if any(_rect_overlap_ratio(bbox, tb) > 0.5 for tb in table_bboxes):
                    continue
                page_items.append(
                    (
                        bbox[1],
                        {
                            "doc_id": doc_id,
                            "page": page_idx,
                            "text": txt,
                            "block_type": "paragraph",
                            "heading_path": [],
                            "bbox": bbox,
                            "page_height": page_h,
                        },
                    )
                )

            page_items.sort(key=lambda item: item[0])
            blocks.extend(item[1] for item in page_items)

    return blocks


def _markdown_page_to_blocks(
    md_text: str,
    doc_id: str,
    page_num: int,
    heading_stack: List[Tuple[int, str]],
) -> List[Dict[str, Any]]:
    """Split a page's Markdown into heading / table / paragraph blocks."""
    lines = md_text.splitlines()
    blocks: List[Dict[str, Any]] = []
    para_buf: List[str] = []
    table_buf: List[str] = []

    def current_path() -> List[str]:
        return [title for _, title in heading_stack]

    def flush_para() -> None:
        if para_buf:
            txt = "\n".join(para_buf).strip()
            para_buf.clear()
            if txt:
                blocks.append(
                    {
                        "doc_id": doc_id,
                        "page": page_num,
                        "text": txt,
                        "block_type": "paragraph",
                        "heading_path": current_path(),
                        "bbox": None,
                        "page_height": None,
                    }
                )

    def flush_table() -> None:
        if table_buf:
            txt = "\n".join(table_buf).strip()
            table_buf.clear()
            if txt:
                blocks.append(
                    {
                        "doc_id": doc_id,
                        "page": page_num,
                        "text": txt,
                        "block_type": "table",
                        "heading_path": current_path(),
                        "bbox": None,
                        "page_height": None,
                    }
                )

    heading_re = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
    table_line_re = re.compile(r"^\s*\|.*\|\s*$")

    for line in lines:
        m = heading_re.match(line)
        if m:
            flush_table()
            flush_para()
            level = len(m.group(1))
            title = re.sub(r"[*_`]+", "", m.group(2)).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if title:
                heading_stack.append((level, title))
            blocks.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "text": f"{'#' * level} {title}",
                    "block_type": "heading",
                    "heading_path": current_path(),
                    "bbox": None,
                    "page_height": None,
                }
            )
            continue

        if table_line_re.match(line):
            flush_para()
            table_buf.append(line)
            continue

        if table_buf:
            flush_table()

        if not line.strip():
            flush_para()
        else:
            para_buf.append(line)

    flush_table()
    flush_para()
    return blocks


def parse_pymupdf4llm_md(pdf_path: Path, doc_id: str) -> List[Dict[str, Any]]:
    """Parse PDF into structured Markdown blocks via pymupdf4llm."""
    import pymupdf4llm  # type: ignore

    page_chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    blocks: List[Dict[str, Any]] = []
    heading_stack: List[Tuple[int, str]] = []

    for idx, chunk in enumerate(page_chunks, start=1):
        md_text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        meta = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
        page_num = int(meta.get("page", idx)) if isinstance(meta, dict) else idx
        page_blocks = _markdown_page_to_blocks(md_text, doc_id, page_num, heading_stack)
        blocks.extend(page_blocks)

    return blocks


def parse_docling_md(
    pdf_path: Path,
    doc_id: str,
    docling_python: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Parse PDF via Docling (in .venv-docling subprocess), OCR disabled for digital PDFs."""
    root = Path(__file__).resolve().parent.parent.parent
    py_exe = docling_python or (root / ".venv-docling" / "Scripts" / "python.exe")
    if not py_exe.exists():
        raise FileNotFoundError(
            f"Docling Python environment not found at {py_exe}. "
            "Create .venv-docling or pass docling_python path."
        )

    helper_code = r"""
import json, sys
from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

pdf_path, out_json = sys.argv[1], sys.argv[2]
opts = PdfPipelineOptions(do_ocr=False)
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)
res = converter.convert(pdf_path)
doc = res.document

# Export markdown per page if possible, else full document
pages_md = {}
num_pages = len(getattr(doc, "pages", {}) or {})
if num_pages > 0:
    for pno in range(1, num_pages + 1):
        try:
            pages_md[str(pno)] = doc.export_to_markdown(page_no=pno)
        except TypeError:
            pages_md["1"] = doc.export_to_markdown()
            break
else:
    pages_md["1"] = doc.export_to_markdown()

Path(out_json).write_text(json.dumps(pages_md, ensure_ascii=False), encoding="utf-8")
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "docling_pages.json"
        proc = subprocess.run(
            [str(py_exe), "-c", helper_code, str(pdf_path), str(out_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Docling subprocess failed ({proc.returncode}): {proc.stderr[-1000:]}")
        pages_md: Dict[str, str] = json.loads(out_json.read_text(encoding="utf-8"))

    blocks: List[Dict[str, Any]] = []
    heading_stack: List[Tuple[int, str]] = []
    for pno_str in sorted(pages_md.keys(), key=lambda x: int(x)):
        page_blocks = _markdown_page_to_blocks(pages_md[pno_str], doc_id, int(pno_str), heading_stack)
        blocks.extend(page_blocks)
    return blocks


def parse_document(
    pdf_path: Path,
    doc_id: str,
    parser_name: str,
    docling_python: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    if parser_name == "pymupdf_text":
        return parse_pymupdf_text(pdf_path, doc_id)
    if parser_name == "pymupdf4llm_md":
        return parse_pymupdf4llm_md(pdf_path, doc_id)
    if parser_name == "docling_md":
        return parse_docling_md(pdf_path, doc_id, docling_python=docling_python)
    raise ValueError(f"Unknown parser: {parser_name}")
