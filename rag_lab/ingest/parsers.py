"""Document parsers returning a unified list of blocks.

Unified block schema:
    {
        "doc_id": str,
        "page": int | None,               # 1-based page for PDF, None for DOCX
        "text": str,
        "block_type": str,                # "paragraph" | "heading" | "table" | "other"
        "heading_path": list[str],        # [] if parser does not extract headings
        "section_index": int | None,      # set for DOCX (and optional)
        "paragraph_index": int | None,    # set for DOCX (0-based body element index)
        "bbox": tuple | None,             # optional (x0, y0, x1, y1)
        "page_height": float | None,      # optional page height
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
                                        "section_index": None,
                                        "paragraph_index": None,
                                        "bbox": tb,
                                        "page_height": page_h,
                                    },
                                )
                            )
            except Exception:
                pass

            for raw_b in page.get_text("blocks"):
                if len(raw_b) < 7 or raw_b[6] != 0:
                    continue
                bbox = (float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]))
                txt = (raw_b[4] or "").strip()
                if not txt:
                    continue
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
                            "section_index": None,
                            "paragraph_index": None,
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
    page_num: Optional[int],
    heading_stack: List[Tuple[int, str]],
) -> List[Dict[str, Any]]:
    """Split Markdown into heading / table / paragraph blocks."""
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
                        "section_index": None,
                        "paragraph_index": None,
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
                        "section_index": None,
                        "paragraph_index": None,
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
                    "section_index": None,
                    "paragraph_index": None,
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
    """Parse PDF into structured Markdown blocks via pymupdf4llm (page_chunks=True)."""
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


def _docx_heading_level(style_name: str) -> Optional[int]:
    if not style_name:
        return None
    m = re.match(r"^(?:heading|заголовок)\s*(\d+)$", style_name.strip(), re.I)
    if m:
        return int(m.group(1))
    if style_name.strip().lower() in ("title", "название"):
        return 1
    return None


def _docx_table_to_markdown_unrolled(tbl) -> str:
    """Convert a python-docx Table to Markdown, unrolling merged cells (horizontal & vertical)."""
    W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    grid: List[List[str]] = []
    prev_row_vals: List[str] = []

    for row in tbl.rows:
        row_vals: List[str] = []
        for col_idx, cell in enumerate(row.cells):
            tc = cell._tc
            tcPr = tc.find(f"{W_NS}tcPr")
            vmerge = tcPr.find(f"{W_NS}vMerge") if tcPr is not None else None
            txt = re.sub(r"\s+", " ", cell.text or "").strip()

            # Vertical merge continuation: vMerge present without val="restart"
            if vmerge is not None and vmerge.get(f"{W_NS}val") != "restart":
                if not txt and col_idx < len(prev_row_vals):
                    txt = prev_row_vals[col_idx]
            row_vals.append(txt)

        grid.append(row_vals)
        prev_row_vals = row_vals

    return _grid_to_markdown(grid)


def parse_docx_text(docx_path: Path, doc_id: str) -> List[Dict[str, Any]]:
    """Parse DOCX in reading order (paragraphs + tables), ignoring Word headers/footers.

    Sets page=None, tracks section_index and paragraph_index.
    """
    from docx import Document  # type: ignore
    from docx.oxml.table import CT_Tbl  # type: ignore
    from docx.oxml.text.paragraph import CT_P  # type: ignore
    from docx.table import Table  # type: ignore
    from docx.text.paragraph import Paragraph  # type: ignore

    doc = Document(str(docx_path))
    blocks: List[Dict[str, Any]] = []
    heading_stack: List[Tuple[int, str]] = []
    section_idx = 0
    elem_idx = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            txt = (para.text or "").strip()
            if not txt:
                continue
            style_name = para.style.name if para.style is not None else ""
            level = _docx_heading_level(style_name)
            if level is not None:
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, txt))
                section_idx += 1
                blocks.append(
                    {
                        "doc_id": doc_id,
                        "page": None,
                        "text": f"{'#' * level} {txt}",
                        "block_type": "heading",
                        "heading_path": [t for _, t in heading_stack],
                        "section_index": section_idx,
                        "paragraph_index": elem_idx,
                        "bbox": None,
                        "page_height": None,
                    }
                )
            else:
                blocks.append(
                    {
                        "doc_id": doc_id,
                        "page": None,
                        "text": txt,
                        "block_type": "paragraph",
                        "heading_path": [t for _, t in heading_stack],
                        "section_index": section_idx,
                        "paragraph_index": elem_idx,
                        "bbox": None,
                        "page_height": None,
                    }
                )
            elem_idx += 1
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            md = _docx_table_to_markdown_unrolled(tbl)
            if md:
                blocks.append(
                    {
                        "doc_id": doc_id,
                        "page": None,
                        "text": md,
                        "block_type": "table",
                        "heading_path": [t for _, t in heading_stack],
                        "section_index": section_idx,
                        "paragraph_index": elem_idx,
                        "bbox": None,
                        "page_height": None,
                    }
                )
                elem_idx += 1

    return blocks


def parse_docling_batch(
    doc_items: List[Tuple[str, Path]],
    docling_python: Optional[Path] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, float]]:
    """Run Docling ONCE in .venv-docling subprocess for a batch of PDF/DOCX files.

    Avoids reloading Docling/PyTorch weights per document and disables OCR for PDFs.
    Returns ({doc_id: blocks}, {doc_id: elapsed_s}).
    """
    root = Path(__file__).resolve().parent.parent.parent
    py_exe = docling_python or (root / ".venv-docling" / "Scripts" / "python.exe")
    if not py_exe.exists():
        raise FileNotFoundError(f"Docling Python not found at {py_exe}")

    helper_code = r"""
import json, sys, time
from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

in_json, out_json = sys.argv[1], sys.argv[2]
items = json.loads(Path(in_json).read_text(encoding="utf-8"))

opts = PdfPipelineOptions(do_ocr=False)
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
)

results = {}
timings = {}
for item in items:
    doc_id = item["doc_id"]
    path = Path(item["path"])
    is_pdf = path.suffix.lower() == ".pdf"
    t0 = time.perf_counter()
    conv = converter.convert(str(path))
    doc = conv.document
    pages_md = {}
    if is_pdf:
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
    else:
        pages_md["none"] = doc.export_to_markdown()
    timings[doc_id] = round(time.perf_counter() - t0, 3)
    results[doc_id] = pages_md
    print(f"  [docling] {doc_id} ({path.suffix.lower()}) -> {timings[doc_id]}s", flush=True)

Path(out_json).write_text(
    json.dumps({"results": results, "timings": timings}, ensure_ascii=False),
    encoding="utf-8",
)
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        in_json = Path(tmpdir) / "in.json"
        out_json = Path(tmpdir) / "out.json"
        payload = [{"doc_id": did, "path": str(p)} for did, p in doc_items]
        in_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        proc = subprocess.run(
            [str(py_exe), "-c", helper_code, str(in_json), str(out_json)],
            capture_output=False,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Docling batch subprocess failed with code {proc.returncode}")
        data = json.loads(out_json.read_text(encoding="utf-8"))

    blocks_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for did, pages_md in data["results"].items():
        blocks: List[Dict[str, Any]] = []
        heading_stack: List[Tuple[int, str]] = []
        if "none" in pages_md:
            # DOCX via Docling: no page numbers, assign section/paragraph indices
            raw_b = _markdown_page_to_blocks(pages_md["none"], did, None, heading_stack)
            sec = 0
            for idx, b in enumerate(raw_b):
                if b["block_type"] == "heading":
                    sec += 1
                b["section_index"] = sec
                b["paragraph_index"] = idx
            blocks.extend(raw_b)
        else:
            for pno_str in sorted(pages_md.keys(), key=lambda x: int(x)):
                blocks.extend(_markdown_page_to_blocks(pages_md[pno_str], did, int(pno_str), heading_stack))
        blocks_by_doc[did] = blocks

    return blocks_by_doc, data["timings"]


def parse_document(
    file_path: Path,
    doc_id: str,
    parser_name: str,
    docling_python: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if parser_name == "docx_text" or (suffix == ".docx" and parser_name in ("pymupdf_text", "pymupdf4llm_md")):
        return parse_docx_text(file_path, doc_id)
    if parser_name == "pymupdf_text":
        return parse_pymupdf_text(file_path, doc_id)
    if parser_name == "pymupdf4llm_md":
        return parse_pymupdf4llm_md(file_path, doc_id)
    if parser_name == "docling_md":
        blocks_map, _ = parse_docling_batch([(doc_id, file_path)], docling_python=docling_python)
        return blocks_map.get(doc_id, [])
    raise ValueError(f"Unknown parser: {parser_name}")
