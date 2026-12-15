"""Configurable ingest runner with unified PDF header/footer cleaning and glue_suspects metrics.

Usage:
    python -m rag_lab.ingest.run_ingest --config configs/ingest_baseline.yaml
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from rag_lab.ingest.chunkers import TOKENIZER_NAME, TokenCounter, chunk_blocks
from rag_lab.ingest.cleaning import (
    DEFAULT_CLEANING_FLAGS,
    clean_blocks,
    detect_pdf_header_footer_map,
)
from rag_lab.ingest.parsers import parse_docling_batch, parse_document

ROOT = Path(__file__).resolve().parent.parent.parent

# Word token regex (letters only, length >= 6)
_WORD_RE = re.compile(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]{6,}")
_GLUE_CASE_RE = re.compile(r"[a-zа-яёәіңғүұқөһ][A-ZА-ЯЁӘІҢҒҮҰҚӨҺ]")
_GLUE_SCRIPT_RE = re.compile(
    r"[а-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ][a-zA-Z]|[a-zA-Z][а-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]"
)


def detect_glue_suspects(texts: List[str], max_examples: int = 5) -> Tuple[int, List[str]]:
    """Count glued-word suspects (camelCase inside >=6-char word or Cyrillic+Latin touch)."""
    count = 0
    examples: List[str] = []
    seen = set()
    for txt in texts:
        for m in _WORD_RE.finditer(txt):
            w = m.group(0)
            if _GLUE_CASE_RE.search(w) or _GLUE_SCRIPT_RE.search(w):
                count += 1
                if len(examples) < max_examples and w not in seen:
                    seen.add(w)
                    examples.append(w)
    return count, examples


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not_installed"


def _percentile(values: List[int], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return float(s[f] * (c - k) + s[c] * (k - f))


def _load_manifest(manifest_path: Path, doc_filter: Dict[str, Any]) -> List[Dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    want_status = doc_filter.get("status", "active")
    only_ids = set(doc_filter.get("doc_ids") or [])

    filtered: List[Dict[str, str]] = []
    for row in rows:
        status = (row.get("status") or "").strip().lower()
        if status == "excluded":
            continue
        if want_status and status != want_status:
            continue
        if only_ids and row.get("doc_id") not in only_ids:
            continue
        filtered.append(row)
    return filtered


def _write_stats_md(
    stats_path: Path,
    run_id: str,
    cfg: Dict[str, Any],
    all_chunks: List[Dict[str, Any]],
    per_doc_stats: List[Dict[str, Any]],
    timings: Dict[str, float],
    glue_count: int,
    glue_examples: List[str],
) -> None:
    lengths = [c["n_tokens"] for c in all_chunks]
    empty_chunks = sum(1 for c in all_chunks if not c["text"].strip())
    short_chunks = sum(1 for c in all_chunks if 0 < c["n_tokens"] < 20)
    table_chunks = sum(1 for c in all_chunks if c["block_type"] == "table")
    total_removed = sum(d["cleaning"]["total_chars_removed"] for d in per_doc_stats)

    med = statistics.median(lengths) if lengths else 0.0
    mean = statistics.mean(lengths) if lengths else 0.0
    p95 = _percentile(lengths, 95) if lengths else 0.0
    min_l = min(lengths) if lengths else 0
    max_l = max(lengths) if lengths else 0

    lines = [
        f"# Ingest Stats: `{run_id}`",
        "",
        f"- **Parser:** `{cfg['parser']}` (для DOCX: `{'docling_md' if cfg['parser'] == 'docling_md' else 'docx_text'}`)",
        f"- **Chunker:** `{cfg['chunker']}`",
        f"- **Cleaning:** `{cfg.get('cleaning', {})}`",
        f"- **Документов обработано:** {len(per_doc_stats)}",
        f"- **Всего чанков:** {len(all_chunks)} (из них табличных: {table_chunks})",
        f"- **Длина чанков (токены `{TOKENIZER_NAME}`):** min={min_l}, median={med:.1f}, mean={mean:.1f}, p95={p95:.1f}, max={max_l}",
        f"- **Пустых чанков:** {empty_chunks} | **Слишком коротких (<20 токенов):** {short_chunks}",
        f"- **Символов удалено очисткой (всего):** {total_removed}",
        f"- **glue_suspects:** {glue_count} (примеры: `{glue_examples}`)",
        f"- **Время работы:** parse={timings['parse_s']:.2f}s, clean={timings['clean_s']:.2f}s, chunk={timings['chunk_s']:.2f}s, total={timings['total_s']:.2f}s",
        "",
        "## Статистика по документам",
        "",
        "| doc_id | fmt | parser_used | lang | blocks_raw | blocks_clean | chunks | tables | removed_total | headers_footers | glue_suspects |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in per_doc_stats:
        cl = d["cleaning"]
        lines.append(
            f"| `{d['doc_id']}` | {d['format']} | `{d['parser_used']}` | {d['language']} | "
            f"{d['blocks_raw']} | {d['blocks_clean']} | {d['chunks']} | {d['table_chunks']} | "
            f"{cl['total_chars_removed']} | {cl['remove_headers_footers']} | {d['glue_suspects']} |"
        )

    stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ingest(config_path: Path) -> Path:
    t_total_start = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    run_id = cfg["run_id"]
    parser_name = cfg["parser"]
    cleaning_cfg = {**DEFAULT_CLEANING_FLAGS, **(cfg.get("cleaning") or {})}
    chunker_cfg = cfg.get("chunker") or {"type": "fixed", "chunk_size": 400, "chunk_overlap": 60}
    doc_filter = cfg.get("doc_filter") or {"status": "active"}

    manifest_path = ROOT / cfg.get("manifest_path", "corpus/manifest.csv")
    raw_dir = ROOT / cfg.get("raw_dir", "corpus/raw")
    out_dir = ROOT / "data" / "chunks" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = _load_manifest(manifest_path, doc_filter)
    counter = TokenCounter()
    _ = counter.count("warmup")

    # Resolve available local files
    valid_docs: List[Tuple[Dict[str, str], Path]] = []
    for row in docs:
        doc_id = row["doc_id"].strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        fpath = raw_dir / f"{doc_id}.{fmt}"
        if not fpath.exists():
            print(f"[WARN] Missing local file for active doc {doc_id}: {fpath}", flush=True)
            continue
        valid_docs.append((row, fpath))

    # If parser is docling_md, run Docling ONCE in batch mode to avoid reloading weights per doc
    docling_blocks_map: Dict[str, List[Dict[str, Any]]] = {}
    docling_timings: Dict[str, float] = {}
    t_parse = 0.0
    if parser_name == "docling_md":
        t0 = time.perf_counter()
        batch_items = [(row["doc_id"].strip(), fpath) for row, fpath in valid_docs]
        docling_blocks_map, docling_timings = parse_docling_batch(batch_items)
        t_parse += time.perf_counter() - t0

    all_chunks: List[Dict[str, Any]] = []
    per_doc_stats: List[Dict[str, Any]] = []
    t_clean = 0.0
    t_chunk = 0.0

    for row, fpath in valid_docs:
        doc_id = row["doc_id"].strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        language = (row.get("language") or "").strip() or "unknown"
        version_note = (row.get("version_note") or "").strip() or None
        access_role = (row.get("access_role_sim") or "").strip() or None

        effective_parser = (
            "docx_text" if (fmt == "docx" and parser_name in ("pymupdf_text", "pymupdf4llm_md")) else parser_name
        )

        if parser_name == "docling_md":
            raw_blocks = docling_blocks_map.get(doc_id, [])
        else:
            t0 = time.perf_counter()
            raw_blocks = parse_document(fpath, doc_id=doc_id, parser_name=effective_parser)
            t_parse += time.perf_counter() - t0

        t0 = time.perf_counter()
        if cleaning_cfg.get("enabled", True):
            # Unified PDF header/footer detection via PyMuPDF bbox for ALL parsers
            rm_map = None
            if fmt == "pdf" and cleaning_cfg.get("remove_headers_footers", True):
                rm_map = detect_pdf_header_footer_map(
                    fpath,
                    zone_ratio=float(cleaning_cfg.get("header_footer_zone_ratio", 0.12)),
                    min_page_ratio=float(cleaning_cfg.get("header_footer_min_page_ratio", 0.40)),
                )
            elif fmt == "docx":
                rm_map = {}  # Word headers/footers not read by parser
            cleaned_blocks, clean_stats = clean_blocks(raw_blocks, flags=cleaning_cfg, page_remove_map=rm_map)
        else:
            cleaned_blocks = raw_blocks
            clean_stats = {
                "remove_headers_footers": 0,
                "clean_pua_and_bullets": 0,
                "fix_hyphenation": 0,
                "normalize_whitespace": 0,
                "unicode_nfkc": 0,
                "total_chars_removed": 0,
            }
        t_clean += time.perf_counter() - t0

        t0 = time.perf_counter()
        doc_chunks = chunk_blocks(cleaned_blocks, doc_id=doc_id, chunker_cfg=chunker_cfg, counter=counter)
        t_chunk += time.perf_counter() - t0

        chunker_label = (
            f"{chunker_cfg.get('type')}_"
            f"{chunker_cfg.get('chunk_size', chunker_cfg.get('parent_size', ''))}_"
            f"{chunker_cfg.get('chunk_overlap', chunker_cfg.get('child_size', ''))}"
        ).strip("_")

        doc_glue_count, _ = detect_glue_suspects([c["text"] for c in doc_chunks])

        for ch in doc_chunks:
            record = {
                "chunk_id": ch["chunk_id"],
                "doc_id": doc_id,
                "parent_id": ch.get("parent_id"),
                "page_start": ch["page_start"],
                "page_end": ch["page_end"],
                "section_index": ch.get("section_index"),
                "paragraph_range": ch.get("paragraph_range"),
                "heading_path": ch["heading_path"],
                "language": language,
                "text": ch["text"],
                "n_tokens": ch["n_tokens"],
                "block_type": ch["block_type"],
                "parser": effective_parser,
                "chunker": chunker_label,
                "cleaning_flags": cleaning_cfg,
                "access_role_sim": access_role,
                "doc_version_note": version_note,
            }
            all_chunks.append(record)

        per_doc_stats.append(
            {
                "doc_id": doc_id,
                "format": fmt,
                "parser_used": effective_parser,
                "language": language,
                "blocks_raw": len(raw_blocks),
                "blocks_clean": len(cleaned_blocks),
                "chunks": len(doc_chunks),
                "table_chunks": sum(1 for c in doc_chunks if c["block_type"] == "table"),
                "cleaning": clean_stats,
                "glue_suspects": doc_glue_count,
                "docling_s": docling_timings.get(doc_id),
            }
        )
        print(
            f"  [{doc_id}] ({fmt}/{effective_parser}) blocks={len(raw_blocks)}->{len(cleaned_blocks)}, "
            f"chunks={len(doc_chunks)}, removed={clean_stats['total_chars_removed']}, glue={doc_glue_count}",
            flush=True,
        )

    total_s = time.perf_counter() - t_total_start
    timings = {
        "parse_s": round(t_parse, 3),
        "clean_s": round(t_clean, 3),
        "chunk_s": round(t_chunk, 3),
        "total_s": round(total_s, 3),
    }
    total_glue, glue_examples = detect_glue_suspects([c["text"] for c in all_chunks], max_examples=5)

    # 1. chunks.jsonl
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for rec in all_chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 2. run_config.yaml
    (out_dir / "run_config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    # 3. run_meta.json
    meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "python_version": sys.version.split()[0],
        "tokenizer": TOKENIZER_NAME,
        "versions": {
            "pymupdf": _pkg_version("pymupdf"),
            "pymupdf4llm": _pkg_version("pymupdf4llm"),
            "pdfplumber": _pkg_version("pdfplumber"),
            "python-docx": _pkg_version("python-docx"),
            "transformers": _pkg_version("transformers"),
            "pyyaml": _pkg_version("PyYAML"),
        },
        "documents_processed": len(per_doc_stats),
        "total_chunks": len(all_chunks),
        "glue_suspects": total_glue,
        "glue_examples": glue_examples,
        "timings": timings,
        "docling_per_doc_s": docling_timings or None,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 4. ingest_stats.md
    _write_stats_md(
        out_dir / "ingest_stats.md",
        run_id,
        cfg,
        all_chunks,
        per_doc_stats,
        timings,
        total_glue,
        glue_examples,
    )
    print(
        f"Ingest run '{run_id}' complete -> {out_dir} "
        f"({len(all_chunks)} chunks, glue={total_glue}, {total_s:.2f}s)"
    )
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Run configurable RAG ingest pipeline")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML ingest config")
    args = parser.parse_args()
    run_ingest(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
