"""Configurable ingest runner with hard token limit, row_split, camel_glue & mixed_script metrics.

Usage:
    python -m rag_lab.ingest.run_ingest --config configs/grid_pymupdf_text_fixed.yaml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
from typing import Any, Dict, List, Tuple

import yaml

from rag_lab.ingest.chunkers import DEFAULT_MAX_TOKENS_HARD, TOKENIZER_NAME, TokenCounter, chunk_blocks
from rag_lab.ingest.cleaning import (
    DEFAULT_CLEANING_FLAGS,
    clean_blocks,
    detect_pdf_header_footer_map,
)
from rag_lab.ingest.parsers import parse_docling_batch, parse_document

ROOT = Path(__file__).resolve().parent.parent.parent

_WORD_6_RE = re.compile(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]{6,}")
_WORD_4_RE = re.compile(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]{4,}")
_CAMEL_GLUE_RE = re.compile(r"[a-zа-яёәіңғүұқөһ][A-ZА-ЯЁӘІҢҒҮҰҚӨҺ]")
_CYR_RE = re.compile(r"[а-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]")
_LAT_RE = re.compile(r"[a-zA-Z]")


def detect_glue_metrics(texts: List[str], max_examples: int = 10) -> Dict[str, Any]:
    """Compute camel_glue and mixed_script separately, with up to max_examples each."""
    camel_count = 0
    camel_examples: List[str] = []
    camel_seen = set()

    mixed_count = 0
    mixed_examples: List[str] = []
    mixed_seen = set()

    for txt in texts:
        for m in _WORD_6_RE.finditer(txt):
            w = m.group(0)
            if _CAMEL_GLUE_RE.search(w):
                camel_count += 1
                if len(camel_examples) < max_examples and w not in camel_seen:
                    camel_seen.add(w)
                    camel_examples.append(w)

        for m in _WORD_4_RE.finditer(txt):
            w = m.group(0)
            if _CYR_RE.search(w) and _LAT_RE.search(w):
                mixed_count += 1
                if len(mixed_examples) < max_examples and w not in mixed_seen:
                    mixed_seen.add(w)
                    mixed_examples.append(w)

    return {
        "camel_glue": camel_count,
        "camel_glue_examples": camel_examples,
        "mixed_script": mixed_count,
        "mixed_script_examples": mixed_examples,
    }


def _compute_corpus_version(valid_docs: List[Tuple[Dict[str, str], Path]]) -> str:
    h = hashlib.sha256()
    for row, _ in sorted(valid_docs, key=lambda x: x[0]["doc_id"].strip()):
        did = row["doc_id"].strip()
        sha = (row.get("sha256") or "").strip()
        h.update(f"{did}:{sha}\n".encode("utf-8"))
    return h.hexdigest()


def _build_doc_prefix(title: str, source_org: str, heading_path: List[str] | str) -> str:
    if isinstance(heading_path, list):
        h_str = " > ".join(str(x).strip() for x in heading_path if str(x).strip()) or "—"
    else:
        h_str = str(heading_path or "").strip() or "—"
    t_str = (title or "").strip() or "—"
    o_str = (source_org or "").strip() or "—"
    return f"Документ: {t_str} | Организация: {o_str} | Раздел: {h_str}\n"


def _apply_prepend_title(
    ch: Dict[str, Any],
    doc_title: str,
    source_org: str,
    max_tokens_hard: int,
    counter: TokenCounter,
) -> Tuple[str, int]:
    """Build index_text with contextual prefix while strictly respecting max_tokens_hard and never altering ch['text']."""
    prefix = _build_doc_prefix(doc_title, source_org, ch.get("heading_path") or [])
    candidate = prefix + ch["text"]
    n_tok = counter.count(candidate)
    if n_tok <= max_tokens_hard:
        return candidate, n_tok
    # Trim heading_path / title inside prefix if a very long heading pushed over budget
    short_title = doc_title[:120]
    short_org = source_org[:60]
    prefix = _build_doc_prefix(short_title, short_org, "—")
    candidate = prefix + ch["text"]
    n_tok = counter.count(candidate)
    if n_tok <= max_tokens_hard:
        return candidate, n_tok
    # Last resort: shorten prefix to minimal doc title so ch['text'] stays untouched
    prefix = f"Документ: {short_title[:60]}\n"
    candidate = prefix + ch["text"]
    n_tok = counter.count(candidate)
    return candidate, n_tok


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
    glue: Dict[str, Any],
    mixed_fixed_total: int,
    mixed_fixed_examples: List[Tuple[str, str]],
) -> None:
    lengths = [c["n_tokens"] for c in all_chunks]
    empty_chunks = sum(1 for c in all_chunks if not c["text"].strip())
    short_chunks = sum(1 for c in all_chunks if 0 < c["n_tokens"] < 20)
    table_chunks = sum(1 for c in all_chunks if c["block_type"] == "table")
    row_split_chunks = sum(1 for c in all_chunks if c.get("row_split"))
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
        f"- **Документов обработано:** {len(per_doc_stats)}",
        f"- **Всего чанков:** {len(all_chunks)} (табличных: {table_chunks}, `row_split=true`: {row_split_chunks})",
        f"- **Длина чанков (токены `{TOKENIZER_NAME}`):** min={min_l}, median={med:.1f}, mean={mean:.1f}, p95={p95:.1f}, max={max_l}",
        f"- **Пустых чанков:** {empty_chunks} | **Слишком коротких (<20 токенов):** {short_chunks}",
        f"- **Символов удалено очисткой (всего):** {total_removed}",
        f"- **camel_glue:** {glue['camel_glue']} (примеры: `{glue['camel_glue_examples']}`)",
        f"- **mixed_script:** {glue['mixed_script']} (примеры: `{glue['mixed_script_examples']}`)",
        f"- **normalize_mixed_script исправлено слов:** {mixed_fixed_total}",
        f"- **Время работы:** parse={timings['parse_s']:.2f}s, clean={timings['clean_s']:.2f}s, chunk={timings['chunk_s']:.2f}s, total={timings['total_s']:.2f}s",
        "",
    ]

    if mixed_fixed_examples:
        lines.append("### Примеры исправлений `normalize_mixed_script` (до → после)")
        lines.append("")
        for before, after in mixed_fixed_examples[:20]:
            lines.append(f"- `{before}` → `{after}`")
        lines.append("")

    lines.extend([
        "## Статистика по документам",
        "",
        "| doc_id | fmt | parser_used | lang | chunks | tables | row_split | removed_total | camel_glue | mixed_script | mixed_fixed |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for d in per_doc_stats:
        cl = d["cleaning"]
        lines.append(
            f"| `{d['doc_id']}` | {d['format']} | `{d['parser_used']}` | {d['language']} | "
            f"{d['chunks']} | {d['table_chunks']} | {d['row_split_chunks']} | "
            f"{cl['total_chars_removed']} | {d['camel_glue']} | {d['mixed_script']} | {cl['mixed_script_words_fixed']} |"
        )

    stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ingest(config_path: Path) -> Path:
    t_total_start = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    run_id = cfg["run_id"]
    parser_name = cfg["parser"]
    prepend_doc_title = bool(
        cfg.get("prepend_doc_title", (cfg.get("chunker") or {}).get("prepend_doc_title", False))
    )
    cleaning_cfg = {**DEFAULT_CLEANING_FLAGS, **(cfg.get("cleaning") or {})}
    chunker_cfg = {
        "max_tokens_hard": DEFAULT_MAX_TOKENS_HARD,
        **(cfg.get("chunker") or {"type": "fixed", "chunk_size": 400, "chunk_overlap": 60}),
    }
    max_tokens_hard = int(chunker_cfg["max_tokens_hard"])
    doc_filter = cfg.get("doc_filter") or {"status": "active"}

    manifest_path = ROOT / cfg.get("manifest_path", "corpus/manifest.csv")
    raw_dir = ROOT / cfg.get("raw_dir", "corpus/raw")
    out_dir = ROOT / "data" / "chunks" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = _load_manifest(manifest_path, doc_filter)
    counter = TokenCounter()
    _ = counter.count("warmup")

    valid_docs: List[Tuple[Dict[str, str], Path]] = []
    for row in docs:
        doc_id = row["doc_id"].strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        fpath = raw_dir / f"{doc_id}.{fmt}"
        if not fpath.exists():
            print(f"[WARN] Missing local file for active doc {doc_id}: {fpath}", flush=True)
            continue
        valid_docs.append((row, fpath))

    corpus_version = _compute_corpus_version(valid_docs)

    docling_blocks_map: Dict[str, List[Dict[str, Any]]] = {}
    docling_timings: Dict[str, float] = {}
    t_parse = 0.0
    if parser_name == "docling_md":
        parse_cache_dir = ROOT / "data" / "chunks" / "_parse_cache"
        parse_cache_file = parse_cache_dir / f"docling_md_{corpus_version[:12]}.json"
        if parse_cache_file.exists() and not cfg.get("disable_parse_cache", False):
            t0 = time.perf_counter()
            cached = json.loads(parse_cache_file.read_text(encoding="utf-8"))
            docling_blocks_map = cached["blocks"]
            docling_timings = cached.get("timings", {})
            t_parse += time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            batch_items = [(row["doc_id"].strip(), fpath) for row, fpath in valid_docs]
            docling_blocks_map, docling_timings = parse_docling_batch(batch_items)
            t_parse += time.perf_counter() - t0
            parse_cache_dir.mkdir(parents=True, exist_ok=True)
            parse_cache_file.write_text(
                json.dumps({"blocks": docling_blocks_map, "timings": docling_timings}, ensure_ascii=False),
                encoding="utf-8",
            )

    all_chunks: List[Dict[str, Any]] = []
    per_doc_stats: List[Dict[str, Any]] = []
    all_mixed_examples: List[Tuple[str, str]] = []
    seen_mixed_pairs = set()
    t_clean = 0.0
    t_chunk = 0.0

    for row, fpath in valid_docs:
        doc_id = row["doc_id"].strip()
        doc_title = (row.get("title") or doc_id).strip()
        source_org = (row.get("source_org") or "").strip()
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
            rm_map = None
            if fmt == "pdf" and cleaning_cfg.get("remove_headers_footers", True):
                rm_map = detect_pdf_header_footer_map(
                    fpath,
                    zone_ratio=float(cleaning_cfg.get("header_footer_zone_ratio", 0.12)),
                    min_page_ratio=float(cleaning_cfg.get("header_footer_min_page_ratio", 0.40)),
                )
            elif fmt == "docx":
                rm_map = {}
            cleaned_blocks, clean_stats = clean_blocks(raw_blocks, flags=cleaning_cfg, page_remove_map=rm_map)
        else:
            cleaned_blocks = raw_blocks
            clean_stats = {
                "remove_headers_footers": 0,
                "clean_pua_and_bullets": 0,
                "fix_hyphenation": 0,
                "normalize_whitespace": 0,
                "unicode_nfkc": 0,
                "mixed_script_words_fixed": 0,
                "mixed_script_examples": [],
                "total_chars_removed": 0,
            }
        t_clean += time.perf_counter() - t0

        for pair in clean_stats.get("mixed_script_examples", []):
            if pair not in seen_mixed_pairs and len(all_mixed_examples) < 30:
                seen_mixed_pairs.add(pair)
                all_mixed_examples.append(tuple(pair))

        t0 = time.perf_counter()
        effective_chunker_cfg = dict(chunker_cfg)
        if prepend_doc_title:
            # Reserve token budget for contextual document header so index_text <= max_tokens_hard
            sample_prefix = _build_doc_prefix(doc_title, source_org, " > ".join(["Раздел"] * 2))
            prefix_budget = min(140, counter.count(sample_prefix) + 12)
            body_hard = max(80, max_tokens_hard - prefix_budget)
            effective_chunker_cfg["max_tokens_hard"] = body_hard
            if "chunk_size" in effective_chunker_cfg:
                effective_chunker_cfg["chunk_size"] = min(int(effective_chunker_cfg["chunk_size"]), body_hard)
        doc_chunks = chunk_blocks(cleaned_blocks, doc_id=doc_id, chunker_cfg=effective_chunker_cfg, counter=counter)
        t_chunk += time.perf_counter() - t0

        # Build index_text (when prepend_doc_title=True) and assert hard limit at ingest time
        for ch in doc_chunks:
            if prepend_doc_title:
                idx_txt, n_tok_idx = _apply_prepend_title(ch, doc_title, source_org, max_tokens_hard, counter)
                ch["index_text"] = idx_txt
                ch["n_tokens_index"] = n_tok_idx
            else:
                ch["index_text"] = None
                ch["n_tokens_index"] = ch["n_tokens"]
            if ch["n_tokens"] > max_tokens_hard or ch["n_tokens_index"] > max_tokens_hard:
                raise RuntimeError(
                    f"Hard token limit violated in {doc_id}/{ch['chunk_id']}: "
                    f"text={ch['n_tokens']}, index={ch['n_tokens_index']} > {max_tokens_hard}"
                )

        chunker_label = (
            f"{chunker_cfg.get('type')}_"
            f"{chunker_cfg.get('chunk_size', chunker_cfg.get('parent_size', ''))}_"
            f"{chunker_cfg.get('chunk_overlap', chunker_cfg.get('child_size', ''))}"
        ).strip("_")

        doc_glue = detect_glue_metrics([c["text"] for c in doc_chunks], max_examples=5)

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
                "index_text": ch["index_text"],
                "n_tokens_index": ch["n_tokens_index"],
                "prepend_doc_title": prepend_doc_title,
                "block_type": ch["block_type"],
                "row_split": bool(ch.get("row_split", False)),
                "parser": effective_parser,
                "chunker": chunker_label,
                "cleaning_flags": {k: v for k, v in cleaning_cfg.items() if k != "brand_allowlist"},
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
                "row_split_chunks": sum(1 for c in doc_chunks if c.get("row_split")),
                "cleaning": {k: v for k, v in clean_stats.items() if k != "mixed_script_examples"},
                "camel_glue": doc_glue["camel_glue"],
                "mixed_script": doc_glue["mixed_script"],
                "docling_s": docling_timings.get(doc_id),
            }
        )
        print(
            f"  [{doc_id}] ({fmt}/{effective_parser}) chunks={len(doc_chunks)} "
            f"(row_split={per_doc_stats[-1]['row_split_chunks']}), "
            f"camel={doc_glue['camel_glue']}, mixed={doc_glue['mixed_script']}, "
            f"mixed_fixed={clean_stats['mixed_script_words_fixed']}",
            flush=True,
        )

    total_s = time.perf_counter() - t_total_start
    timings = {
        "parse_s": round(t_parse, 3),
        "clean_s": round(t_clean, 3),
        "chunk_s": round(t_chunk, 3),
        "total_s": round(total_s, 3),
    }
    glue_all = detect_glue_metrics([c["text"] for c in all_chunks], max_examples=10)
    mixed_fixed_total = sum(d["cleaning"]["mixed_script_words_fixed"] for d in per_doc_stats)

    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for rec in all_chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    (out_dir / "run_config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    meta = {
        "run_id": run_id,
        "corpus_version": corpus_version,
        "prepend_doc_title": prepend_doc_title,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "python_version": sys.version.split()[0],
        "tokenizer": TOKENIZER_NAME,
        "max_tokens_hard": max_tokens_hard,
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
        "row_split_chunks": sum(1 for c in all_chunks if c["row_split"]),
        "camel_glue": glue_all["camel_glue"],
        "camel_glue_examples": glue_all["camel_glue_examples"],
        "mixed_script": glue_all["mixed_script"],
        "mixed_script_examples": glue_all["mixed_script_examples"],
        "mixed_script_words_fixed": mixed_fixed_total,
        "mixed_script_fixed_examples": [list(p) for p in all_mixed_examples[:20]],
        "timings": timings,
        "docling_per_doc_s": docling_timings or None,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _write_stats_md(
        out_dir / "ingest_stats.md",
        run_id,
        cfg,
        all_chunks,
        per_doc_stats,
        timings,
        glue_all,
        mixed_fixed_total,
        all_mixed_examples[:20],
    )
    print(
        f"Ingest run '{run_id}' complete -> {out_dir} "
        f"({len(all_chunks)} chunks, row_split={meta['row_split_chunks']}, "
        f"camel={glue_all['camel_glue']}, mixed={glue_all['mixed_script']}, {total_s:.2f}s)"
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
