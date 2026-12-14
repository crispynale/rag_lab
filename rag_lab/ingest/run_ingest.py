"""Configurable ingest runner.

Usage:
    python -m rag_lab.ingest.run_ingest --config configs/ingest_baseline.yaml
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

from rag_lab.ingest.chunkers import TOKENIZER_NAME, TokenCounter, chunk_blocks
from rag_lab.ingest.cleaning import DEFAULT_CLEANING_FLAGS, clean_blocks
from rag_lab.ingest.parsers import parse_document

ROOT = Path(__file__).resolve().parent.parent.parent


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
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
        f"- **Parser:** `{cfg['parser']}`",
        f"- **Chunker:** `{cfg['chunker']}`",
        f"- **Cleaning:** `{cfg.get('cleaning', {})}`",
        f"- **Документов обработано:** {len(per_doc_stats)}",
        f"- **Всего чанков:** {len(all_chunks)} (из них табличных: {table_chunks})",
        f"- **Длина чанков (токены `{TOKENIZER_NAME}`):** min={min_l}, median={med:.1f}, mean={mean:.1f}, p95={p95:.1f}, max={max_l}",
        f"- **Пустых чанков:** {empty_chunks} | **Слишком коротких (<20 токенов):** {short_chunks}",
        f"- **Символов удалено очисткой (всего):** {total_removed}",
        f"- **Время работы:** parse={timings['parse_s']:.2f}s, clean={timings['clean_s']:.2f}s, chunk={timings['chunk_s']:.2f}s, total={timings['total_s']:.2f}s",
        "",
        "## Статистика по документам",
        "",
        "| doc_id | lang | blocks_raw | blocks_clean | chunks | tables | removed_total | headers_footers | pua_bullets | hyphen | ws | nfkc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in per_doc_stats:
        cl = d["cleaning"]
        lines.append(
            f"| `{d['doc_id']}` | {d['language']} | {d['blocks_raw']} | {d['blocks_clean']} | "
            f"{d['chunks']} | {d['table_chunks']} | {cl['total_chars_removed']} | "
            f"{cl['remove_headers_footers']} | {cl['clean_pua_and_bullets']} | "
            f"{cl['fix_hyphenation']} | {cl['normalize_whitespace']} | {cl['unicode_nfkc']} |"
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
    # Warm tokenizer once
    _ = counter.count("warmup")

    all_chunks: List[Dict[str, Any]] = []
    per_doc_stats: List[Dict[str, Any]] = []
    t_parse = 0.0
    t_clean = 0.0
    t_chunk = 0.0

    for row in docs:
        doc_id = row["doc_id"].strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        pdf_path = raw_dir / f"{doc_id}.{fmt}"
        if not pdf_path.exists():
            print(f"[WARN] Missing local file for active doc {doc_id}: {pdf_path}", flush=True)
            continue

        language = (row.get("language") or "").strip() or "unknown"
        version_note = (row.get("version_note") or "").strip() or None
        access_role = (row.get("access_role_sim") or "").strip() or None

        t0 = time.perf_counter()
        raw_blocks = parse_document(pdf_path, doc_id=doc_id, parser_name=parser_name)
        t_parse += time.perf_counter() - t0

        t0 = time.perf_counter()
        if cleaning_cfg.get("enabled", True):
            cleaned_blocks, clean_stats = clean_blocks(raw_blocks, flags=cleaning_cfg)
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

        for ch in doc_chunks:
            record = {
                "chunk_id": ch["chunk_id"],
                "doc_id": doc_id,
                "parent_id": ch.get("parent_id"),
                "page_start": ch["page_start"],
                "page_end": ch["page_end"],
                "heading_path": ch["heading_path"],
                "language": language,
                "text": ch["text"],
                "n_tokens": ch["n_tokens"],
                "block_type": ch["block_type"],
                "parser": parser_name,
                "chunker": chunker_label,
                "cleaning_flags": cleaning_cfg,
                "access_role_sim": access_role,
                "doc_version_note": version_note,
            }
            all_chunks.append(record)

        per_doc_stats.append(
            {
                "doc_id": doc_id,
                "language": language,
                "blocks_raw": len(raw_blocks),
                "blocks_clean": len(cleaned_blocks),
                "chunks": len(doc_chunks),
                "table_chunks": sum(1 for c in doc_chunks if c["block_type"] == "table"),
                "cleaning": clean_stats,
            }
        )
        print(
            f"  [{doc_id}] blocks={len(raw_blocks)}->{len(cleaned_blocks)}, "
            f"chunks={len(doc_chunks)}, removed_chars={clean_stats['total_chars_removed']}",
            flush=True,
        )

    total_s = time.perf_counter() - t_total_start
    timings = {
        "parse_s": round(t_parse, 3),
        "clean_s": round(t_clean, 3),
        "chunk_s": round(t_chunk, 3),
        "total_s": round(total_s, 3),
    }

    # 1. chunks.jsonl
    chunks_path = out_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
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
            "transformers": _pkg_version("transformers"),
            "pyyaml": _pkg_version("PyYAML"),
        },
        "documents_processed": len(per_doc_stats),
        "total_chunks": len(all_chunks),
        "timings": timings,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 4. ingest_stats.md
    _write_stats_md(out_dir / "ingest_stats.md", run_id, cfg, all_chunks, per_doc_stats, timings)
    print(f"Ingest run '{run_id}' complete -> {out_dir} ({len(all_chunks)} chunks in {total_s:.2f}s)")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Run configurable RAG ingest pipeline")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML ingest config")
    args = parser.parse_args()
    run_ingest(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
