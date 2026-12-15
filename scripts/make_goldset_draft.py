"""Generate a draft goldset (150-200 QA pairs) for manual review.

Usage:
    # Pilot run on 5 passages (requires OPENAI_API_KEY in env):
    python scripts/make_goldset_draft.py --config configs/goldset_draft.yaml --pilot 5

    # Full run (150-200 questions, requires OPENAI_API_KEY in env):
    python scripts/make_goldset_draft.py --config configs/goldset_draft.yaml

    # Prepare passages & corpus index only (no API calls):
    python scripts/make_goldset_draft.py --config configs/goldset_draft.yaml --prepare-passages-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.ingest.chunkers import TokenCounter
from rag_lab.ingest.cleaning import clean_blocks, detect_pdf_header_footer_map
from rag_lab.ingest.parsers import parse_document
from rag_lab.secrets import get_openai_key_with_source

EVAL_DIR = ROOT / "eval"
PROMPT_VERSION = "v1.1"

PAGE1_TABLE_META_RE = re.compile(
    r"(?:edition|редакц\w*|верси\w*|утвержден\w*|протокол\w*)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a careful corporate QA benchmark author creating evaluation questions for an internal organizational RAG system.
Return ONLY valid JSON matching the requested schema, with no markdown fences and no extra text.

Strict rules (v1.1):
1. Self-contained question: EVERY question MUST explicitly name the organization or specific document/policy type (e.g. "в AITU", "в антикоррупционной политике КМГ", "по правилам оценивания магистерских диссертаций AITU", "under KazNMU Code of Academic Integrity"), so that across a corpus of 22 documents from different organizations it unambiguously points to a single source.
2. Paraphrasing: DO NOT copy verbatim phrases longer than 3 consecutive words from the passage into the question; paraphrase naturally so simple keyword matching is not enough.
3. No boilerplate/metadata questions: NEVER ask about document administrative details — edition/revision number, document code/index, approval dates or minutes/protocol numbers, table of contents, title page, headers/footers, or reference lists. Exception: only if such a date or number is a substantive regulatory norm discussed in the body text.
4. Grounding: short_answer must follow strictly from the passage(s); never add outside knowledge.
5. Verbatim evidence: evidence_quote must be an EXACT verbatim substring from the passage (<= 30 words) containing the answer.
6. Follow the requested question language and question_type strictly."""


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _norm_ws_lower(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _is_toc_or_noise(text: str, page: Optional[int]) -> bool:
    t = text.strip()
    if not t:
        return True
    # Table of contents heuristic: many dot leaders or dotted lines
    if t.count("....") >= 3 or len(re.findall(r"\.{4,}", t)) >= 3:
        return True
    # Reference list heuristic
    lower = t.lower()
    if re.search(r"^(?:список литературы|библиография|references|bibliography)\b", lower):
        return True
    # Cover / approval page heuristic on page 1
    if page == 1 and re.search(r"(?:утвержден[оаы]?|approved by|протокол\s*№|minutes\s+no\.)", lower):
        if len(t.split()) < 140:
            return True
    return False


def _lexical_overlap(question: str, quotes: List[str]) -> float:
    q_words = set(re.findall(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]{4,}", (question or "").lower()))
    if not q_words:
        return 0.0
    ev_words = set(
        re.findall(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]{4,}", " ".join(quotes).lower())
    )
    return len(q_words & ev_words) / len(q_words)


def extract_corpus_passages(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Parse & clean active docs (normalize_mixed_script=False) and build candidate passages + corpus search index."""
    manifest_path = ROOT / "corpus" / "manifest.csv"
    raw_dir = ROOT / "corpus" / "raw"
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("status") or "").strip().lower() == "active"]

    # Map parallel_group -> {doc_id: partner_doc_id}
    group_members: Dict[str, List[str]] = {}
    for r in rows:
        pg = (r.get("parallel_group") or "").strip()
        if pg:
            group_members.setdefault(pg, []).append(r["doc_id"].strip())
    pair_map: Dict[str, str] = {}
    for members in group_members.values():
        if len(members) >= 2:
            for d in members:
                others = [m for m in members if m != d]
                if others:
                    pair_map[d] = others[0]

    counter = TokenCounter()
    min_tok = int(cfg.get("min_passage_tokens", 150))
    max_tok = int(cfg.get("max_passage_tokens", 350))
    min_p = int(cfg.get("min_passages_per_doc", 8))
    max_p = int(cfg.get("max_passages_per_doc", 18))
    max_tbl = int(cfg.get("max_table_passages_per_doc", 3))
    rng = random.Random(int(cfg.get("seed", 42)))

    cleaning_flags = {
        "enabled": True,
        "remove_headers_footers": True,
        "header_footer_zone_ratio": 0.12,
        "header_footer_min_page_ratio": 0.40,
        "clean_pua_and_bullets": True,
        "fix_hyphenation": True,
        "normalize_whitespace": True,
        "unicode_nfkc": True,
        "normalize_mixed_script": False,
    }

    doc_blocks_map: Dict[str, List[Dict[str, Any]]] = {}
    doc_meta: Dict[str, Dict[str, str]] = {}
    corpus_search_units: List[Dict[str, Any]] = []

    for row in rows:
        doc_id = row["doc_id"].strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        fpath = raw_dir / f"{doc_id}.{fmt}"
        if not fpath.exists():
            continue
        parser_name = "docx_text" if fmt == "docx" else "pymupdf_text"
        raw_blocks = parse_document(fpath, doc_id=doc_id, parser_name=parser_name)
        rm_map = detect_pdf_header_footer_map(fpath, zone_ratio=0.12, min_page_ratio=0.40) if fmt == "pdf" else {}
        cleaned, _ = clean_blocks(raw_blocks, flags=cleaning_flags, page_remove_map=rm_map)
        doc_blocks_map[doc_id] = cleaned
        doc_meta[doc_id] = row

        for idx, b in enumerate(cleaned):
            corpus_search_units.append({
                "doc_id": doc_id,
                "language": (row.get("language") or "ru").strip(),
                "page": b.get("page"),
                "section_index": b.get("section_index"),
                "paragraph_index": b.get("paragraph_index"),
                "block_type": b.get("block_type", "paragraph"),
                "text": b["text"],
            })

    # Determine per-doc passage quota proportional to total non-table blocks
    doc_sizes = {did: max(1, len(blks)) for did, blks in doc_blocks_map.items()}
    min_sz, max_sz = min(doc_sizes.values()), max(doc_sizes.values())

    selected_passages: List[Dict[str, Any]] = []
    for doc_id, blocks in doc_blocks_map.items():
        row = doc_meta[doc_id]
        lang = (row.get("language") or "ru").strip()
        fmt = (row.get("format") or "pdf").strip().lower()
        doc_title = (row.get("title") or doc_id).strip()
        source_org = (row.get("source_org") or "").strip()
        doc_type = (row.get("doc_type") or "").strip()
        parallel_group = (row.get("parallel_group") or "").strip()

        if max_sz == min_sz:
            quota = (min_p + max_p) // 2
        else:
            frac = (doc_sizes[doc_id] - min_sz) / (max_sz - min_sz)
            quota = round(min_p + frac * (max_p - min_p))

        # Build text passages (150-350 tokens) by grouping consecutive paragraph blocks
        text_candidates: List[Dict[str, Any]] = []
        table_candidates: List[Dict[str, Any]] = []

        i = 0
        while i < len(blocks):
            b = blocks[i]
            if b.get("block_type") == "table":
                t_tok = counter.count(b["text"])
                is_p1_meta_table = (b.get("page") == 1) and bool(PAGE1_TABLE_META_RE.search(b["text"]))
                if (
                    30 <= t_tok <= 460
                    and not is_p1_meta_table
                    and not _is_toc_or_noise(b["text"], b.get("page"))
                ):
                    ctx_before = blocks[i - 1]["text"] if i > 0 else ""
                    ctx_after = blocks[i + 1]["text"] if i + 1 < len(blocks) else ""
                    table_candidates.append({
                        "passage_id": f"{doc_id}__tbl_{len(table_candidates):03d}",
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "source_org": source_org,
                        "doc_type": doc_type,
                        "parallel_group": parallel_group,
                        "language": lang,
                        "format": fmt,
                        "is_table": True,
                        "page": b.get("page"),
                        "section_index": b.get("section_index"),
                        "paragraph_range": [b["paragraph_index"], b["paragraph_index"]] if b.get("paragraph_index") is not None else None,
                        "text": b["text"],
                        "n_tokens": t_tok,
                        "context_before": ctx_before,
                        "context_after": ctx_after,
                    })
                i += 1
                continue

            # Accumulate paragraph blocks until [min_tok, max_tok]
            start_i = i
            acc_texts: List[str] = []
            acc_pages: List[int] = []
            acc_pidxs: List[int] = []
            acc_sidx = b.get("section_index")
            while i < len(blocks) and blocks[i].get("block_type") != "table":
                cand_t = blocks[i]["text"]
                if _is_toc_or_noise(cand_t, blocks[i].get("page")):
                    i += 1
                    break
                joined = "\n\n".join(acc_texts + [cand_t])
                toks = counter.count(joined)
                if toks > max_tok and acc_texts:
                    break
                acc_texts.append(cand_t)
                if blocks[i].get("page") is not None:
                    acc_pages.append(int(blocks[i]["page"]))
                if blocks[i].get("paragraph_index") is not None:
                    acc_pidxs.append(int(blocks[i]["paragraph_index"]))
                i += 1
                if toks >= min_tok:
                    break

            if acc_texts:
                full_t = "\n\n".join(acc_texts)
                n_tok = counter.count(full_t)
                if min_tok <= n_tok <= max_tok + 40 and not _is_toc_or_noise(full_t, acc_pages[0] if acc_pages else None):
                    ctx_before = blocks[start_i - 1]["text"] if start_i > 0 else ""
                    ctx_after = blocks[i]["text"] if i < len(blocks) else ""
                    text_candidates.append({
                        "passage_id": f"{doc_id}__p_{len(text_candidates):03d}",
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "source_org": source_org,
                        "doc_type": doc_type,
                        "parallel_group": parallel_group,
                        "language": lang,
                        "format": fmt,
                        "is_table": False,
                        "page": acc_pages[0] if acc_pages else None,
                        "section_index": acc_sidx,
                        "paragraph_range": [min(acc_pidxs), max(acc_pidxs)] if acc_pidxs else None,
                        "text": full_t,
                        "n_tokens": n_tok,
                        "context_before": ctx_before,
                        "context_after": ctx_after,
                    })
            elif i == start_i:
                i += 1

        # Sample evenly across document
        if len(text_candidates) > quota:
            step = len(text_candidates) / quota
            chosen_text = [text_candidates[int(k * step)] for k in range(quota)]
        else:
            chosen_text = text_candidates

        if len(table_candidates) > max_tbl:
            chosen_tables = rng.sample(table_candidates, max_tbl)
        else:
            chosen_tables = table_candidates

        selected_passages.extend(chosen_text)
        selected_passages.extend(chosen_tables)

    return selected_passages, corpus_search_units, pair_map


def _build_user_prompt(
    qtype: str,
    target_lang: str,
    passage_a: Dict[str, Any],
    passage_b: Optional[Dict[str, Any]] = None,
) -> str:
    lang_label = "Russian" if target_lang == "ru" else "English"
    doc_hdr = (
        f"Document title: {passage_a.get('doc_title') or passage_a['doc_id']}\n"
        f"Organization: {passage_a.get('source_org') or 'unknown'}\n"
        f"Document type: {passage_a.get('doc_type') or 'document'}\n"
        f"IMPORTANT: Explicitly mention the organization or document name/type in the question so it is self-contained across a multi-organization corpus, without copying >3 consecutive words from the passage."
    )

    if qtype == "multi_section" and passage_b is not None:
        return (
            f"{doc_hdr}\n\n"
            f"Generate ONE self-contained {lang_label} question of type `multi_section` whose answer REQUIRES combining "
            f"substantive facts from BOTH Passage A and Passage B (from different sections of the same document).\n"
            f"Do NOT ask about document codes, editions, approval dates, or title-page metadata.\n"
            f"Return JSON: {{\"question\": str, \"short_answer\": str, \"evidence_quote_1\": str, \"evidence_quote_2\": str, \"question_type\": \"multi_section\"}}\n"
            f"Each evidence_quote must be a verbatim substring (<=30 words) from its respective passage.\n\n"
            f"--- PASSAGE A ---\n{passage_a['text']}\n\n"
            f"--- PASSAGE B ---\n{passage_b['text']}"
        )

    if qtype == "unanswerable":
        neigh = "\n".join(
            x for x in [passage_a.get("context_before", ""), passage_a.get("context_after", "")] if x
        ).strip()
        neigh_note = (
            f"\n--- NEIGHBORING PARAGRAPHS (DO NOT ask about topics directly answered here either) ---\n{neigh[:800]}\n"
            if neigh
            else ""
        )
        return (
            f"{doc_hdr}\n\n"
            f"Generate ONE plausible, self-contained {lang_label} question on the substantive topic of this document "
            f"whose answer is NOT present in the passage AND NOT directly mentioned in the neighboring paragraphs of this document.\n"
            f"Do NOT ask about document metadata/editions.\n"
            f"Return JSON: {{\"question\": str, \"short_answer\": \"\", \"evidence_quote\": \"\", \"question_type\": \"unanswerable\"}}\n\n"
            f"--- PASSAGE ---\n{passage_a['text']}{neigh_note}"
        )

    parallel_note = ""
    if qtype == "cross_lingual" and passage_a.get("parallel_group"):
        parallel_note = (
            "NOTE: This document has a parallel translation in the other language in our corpus. "
            "Formulate a nuanced question requiring specific detail/phrasing from this passage rather than a trivial keyword lookup; "
            "the evidence_quote must still be verbatim from THIS passage in its original language.\n"
        )

    type_hints = {
        "factoid": "a specific substantive factual detail (norm, threshold, role, requirement, responsibility — NOT administrative metadata)",
        "procedural": "conditions, steps, or procedure to follow",
        "definition": "the definition or meaning of a term introduced in the passage",
        "table_lookup": "a specific substantive value, criterion, metric, or relationship from the Markdown table (NOT title-page/edition/approval metadata)",
        "cross_lingual": f"a substantive factual or procedural question written strictly in {lang_label} (different from the passage language)",
    }
    hint = type_hints.get(qtype, "a clear factual question")
    return (
        f"{doc_hdr}\n\n"
        f"{parallel_note}"
        f"Generate ONE self-contained, natural question in {lang_label} of type `{qtype}` asking about {hint}.\n"
        f"Return JSON: {{\"question\": str, \"short_answer\": str, \"evidence_quote\": str, \"question_type\": \"{qtype}\"}}\n"
        f"Remember: evidence_quote must be an EXACT verbatim substring (<=30 words) from the passage (in the passage's original language), "
        f"and the question must paraphrase rather than copy >3 consecutive words.\n\n"
        f"--- PASSAGE ---\n{passage_a['text']}"
    )


def _call_openai_json(client, model: str, user_prompt: str) -> Tuple[Optional[Dict[str, Any]], int, int]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if not model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        kwargs["temperature"] = 0.3

    resp = client.chat.completions.create(**kwargs)
    raw = (resp.choices[0].message.content or "").strip()
    usage = getattr(resp, "usage", None)
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    try:
        return json.loads(raw), in_tok, out_tok
    except json.JSONDecodeError:
        return None, in_tok, out_tok


def _make_evidence_obj(passage: Dict[str, Any], quote: str) -> Dict[str, Any]:
    obj: Dict[str, Any] = {"doc_id": passage["doc_id"], "quote": quote}
    if passage.get("page") is not None:
        obj["page"] = passage["page"]
    else:
        obj["section_index"] = passage.get("section_index")
        obj["paragraph_range"] = passage.get("paragraph_range")
    return obj


def _schedule_tasks(
    passages: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    pilot_n: Optional[int],
) -> List[Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]]:
    rng = random.Random(int(cfg.get("seed", 42)))
    text_ps = [p for p in passages if not p["is_table"]]
    table_ps = [p for p in passages if p["is_table"]]
    rng.shuffle(text_ps)
    rng.shuffle(table_ps)

    if pilot_n is not None:
        # Pilot: cover all 7 question types (plus extra factoid when pilot_n >= 8)
        by_doc_p: Dict[str, List[Dict[str, Any]]] = {}
        for p in text_ps:
            by_doc_p.setdefault(p["doc_id"], []).append(p)
        ms_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
        for plist in by_doc_p.values():
            if len(plist) >= 4:
                ms_pair = (plist[0], plist[-1])
                break

        tasks: List[Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]] = []
        pilot_types = [
            "factoid",
            "procedural",
            "definition",
            "table_lookup",
            "multi_section",
            "cross_lingual",
            "unanswerable",
            "factoid",
        ][:pilot_n]
        ti, tbi = 0, 0
        for qt in pilot_types:
            if qt == "table_lookup" and tbi < len(table_ps):
                tasks.append((qt, table_ps[tbi], None))
                tbi += 1
            elif qt == "multi_section" and ms_pair is not None:
                tasks.append((qt, ms_pair[0], ms_pair[1]))
            elif ti < len(text_ps):
                tasks.append((qt, text_ps[ti], None))
                ti += 1
        return tasks

    total = int(cfg.get("target_total_questions", 180))
    dist = cfg.get("distribution") or {}
    counts = {k: max(1, round(total * float(v))) for k, v in dist.items()}

    # Group text passages by doc for multi_section
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for p in text_ps:
        by_doc.setdefault(p["doc_id"], []).append(p)

    tasks = []
    # 1. table_lookup
    for p in table_ps[: counts.get("table_lookup", 18)]:
        tasks.append(("table_lookup", p, None))

    # 2. multi_section (pairs from same doc, distant indices)
    ms_target = counts.get("multi_section", 18)
    doc_ids = list(by_doc.keys())
    rng.shuffle(doc_ids)
    ms_added = 0
    for did in doc_ids:
        plist = by_doc[did]
        if len(plist) >= 4 and ms_added < ms_target:
            tasks.append(("multi_section", plist[0], plist[-1]))
            ms_added += 1
            if len(plist) >= 6 and ms_added < ms_target:
                tasks.append(("multi_section", plist[1], plist[-2]))
                ms_added += 1

    # 3. Remaining single-passage types
    single_types = (
        ["factoid"] * counts.get("factoid", 63)
        + ["procedural"] * counts.get("procedural", 27)
        + ["definition"] * counts.get("definition", 9)
        + ["cross_lingual"] * counts.get("cross_lingual", 22)
        + ["unanswerable"] * counts.get("unanswerable", 23)
    )
    rng.shuffle(single_types)
    for idx, qt in enumerate(single_types):
        p = text_ps[idx % len(text_ps)]
        tasks.append((qt, p, None))

    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate draft goldset QA pairs for manual review")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "goldset_draft.yaml")
    parser.add_argument("--pilot", type=int, default=None, help="Run pilot on N passages (e.g. 5)")
    parser.add_argument("--prepare-passages-only", action="store_true", help="Only build passages & search index, no API calls")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print("Extracting cleaned passages from active corpus...", flush=True)
    passages, search_units, pair_map = extract_corpus_passages(cfg)
    print(
        f"Prepared {len(passages)} candidate passages "
        f"(text={sum(1 for p in passages if not p['is_table'])}, "
        f"table={sum(1 for p in passages if p['is_table'])}) "
        f"and {len(search_units)} corpus search units.",
        flush=True,
    )

    # Save passage context index & corpus search index for eval/review UI
    with (EVAL_DIR / "passages_index.jsonl").open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (EVAL_DIR / "corpus_search_index.jsonl").open("w", encoding="utf-8") as f:
        for u in search_units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")

    if args.prepare_passages_only:
        print("Passage preparation complete (--prepare-passages-only). No OpenAI API calls made.")
        return 0

    api_key, key_source = get_openai_key_with_source()
    print(f"ключ найден: {'да' if api_key else 'нет'}, источник: {key_source}", flush=True)
    if not api_key:
        print(
            "ERROR: OpenAI API key not found via OPENAI_API_KEY env or configs/local_paths.yaml. Stopping.",
            file=sys.stderr,
        )
        return 2

    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=api_key)
    model = str(cfg.get("model", "gpt-6-luna"))
    pricing = cfg.get("pricing_per_1m") or {}
    in_price = float(pricing.get("input_usd", 0.10))
    out_price = float(pricing.get("output_usd", 0.50))
    max_cost_usd = float(cfg.get("max_cost_usd", 1.0))
    tasks = _schedule_tasks(passages, cfg, pilot_n=args.pilot)

    records: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    total_in_tok = 0
    total_out_tok = 0
    api_calls = 0
    stopped_by_budget = False
    created_at = datetime.now(timezone.utc).isoformat()

    for idx, (qtype, pa, pb) in enumerate(tasks, start=1):
        cur_cost = (total_in_tok / 1_000_000) * in_price + (total_out_tok / 1_000_000) * out_price
        if cur_cost >= max_cost_usd:
            stopped_by_budget = True
            print(f"[BUDGET] Reached max_cost_usd={max_cost_usd:.2f} (est=${cur_cost:.4f}); stopping and saving.", flush=True)
            break

        doc_lang = pa["language"] if pa["language"] in ("ru", "en") else "ru"
        target_lang = ("en" if doc_lang == "ru" else "ru") if qtype == "cross_lingual" else doc_lang
        prompt = _build_user_prompt(qtype, target_lang, pa, pb)

        api_calls += 1
        try:
            data, in_t, out_t = _call_openai_json(client, model, prompt)
        except Exception as exc:
            err_name = type(exc).__name__
            print(f"[API ERROR] call {api_calls} ({qtype}/{pa['doc_id']}): {err_name}: {str(exc)[:180]}", flush=True)
            if api_calls == 1:
                print("First API call failed; aborting run.", file=sys.stderr)
                return 3
            rejected.append({"idx": idx, "qtype": qtype, "doc_id": pa["doc_id"], "reason": f"api_error:{err_name}"})
            continue
        total_in_tok += in_t
        total_out_tok += out_t

        if not data or not (data.get("question") or "").strip():
            rejected.append({"idx": idx, "qtype": qtype, "doc_id": pa["doc_id"], "reason": "invalid_json_or_empty"})
            continue

        question = str(data.get("question", "")).strip()
        short_answer = str(data.get("short_answer", "")).strip()
        answerable = qtype != "unanswerable"
        evidence_objs: List[Dict[str, Any]] = []
        quotes_for_overlap: List[str] = []

        if answerable:
            if qtype == "multi_section" and pb is not None:
                q1 = str(data.get("evidence_quote_1", "")).strip()
                q2 = str(data.get("evidence_quote_2", "")).strip()
                ok1 = bool(q1) and _norm_ws_lower(q1) in _norm_ws_lower(pa["text"])
                ok2 = bool(q2) and _norm_ws_lower(q2) in _norm_ws_lower(pb["text"])
                if not (ok1 and ok2):
                    rejected.append({"idx": idx, "qtype": qtype, "doc_id": pa["doc_id"], "reason": "quote_not_substring_multi"})
                    continue
                evidence_objs = [_make_evidence_obj(pa, q1), _make_evidence_obj(pb, q2)]
                quotes_for_overlap = [q1, q2]
            else:
                quote = str(data.get("evidence_quote", "")).strip()
                if not quote or _norm_ws_lower(quote) not in _norm_ws_lower(pa["text"]):
                    rejected.append({"idx": idx, "qtype": qtype, "doc_id": pa["doc_id"], "reason": "quote_not_substring"})
                    continue
                evidence_objs = [_make_evidence_obj(pa, quote)]
                quotes_for_overlap = [quote]

        overlap = _lexical_overlap(question, quotes_for_overlap) if quotes_for_overlap else 0.0
        rec: Dict[str, Any] = {
            "q_id": f"q_{len(records) + 1:04d}",
            "question": question,
            "language": target_lang,
            "question_type": qtype,
            "answerable": answerable,
            "short_answer": short_answer if answerable else "",
            "evidence": evidence_objs,
            "source_passage_id": pa["passage_id"],
            "source_passage_id_2": pb["passage_id"] if pb is not None else None,
            "pair_doc_id": pair_map.get(pa["doc_id"]) if qtype == "cross_lingual" else None,
            "overlap_high": overlap > 0.6,
            "lexical_overlap": round(overlap, 3),
            "generator_model": model,
            "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
            "created_at": created_at,
            "review_status": "pending",
        }
        if not answerable:
            rec["manual_check_note"] = "Проверить вручную на отсутствие ответа в других документах корпуса"
        records.append(rec)

    # Assign deterministic stratified split (dev / test) by (question_type, language) using hash(seed, q_id)
    seed_val = int(cfg.get("seed", 42))
    dev_ratio = float(cfg.get("dev_ratio", 0.30))
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in records:
        key = (r["question_type"], r["language"])
        strata.setdefault(key, []).append(r)
    for group in strata.values():
        group.sort(
            key=lambda x: hashlib.sha256(f"{seed_val}:{x['q_id']}".encode("utf-8")).hexdigest()
        )
        n_dev = round(len(group) * dev_ratio)
        if len(group) >= 2 and n_dev == 0 and dev_ratio > 0:
            n_dev = 1
        for i_g, item in enumerate(group):
            item["split"] = "dev" if i_g < n_dev else "test"

    out_prefix = "goldset_pilot" if args.pilot else "goldset_draft"
    jsonl_path = EVAL_DIR / f"{out_prefix}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    est_cost = (total_in_tok / 1_000_000) * in_price + (total_out_tok / 1_000_000) * out_price

    meta = {
        "mode": f"pilot_{args.pilot}" if args.pilot else "full",
        "seed": cfg.get("seed", 42),
        "model": model,
        "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
        "git_commit": _git_commit(),
        "created_at": created_at,
        "api_calls": api_calls,
        "accepted_drafts": len(records),
        "rejected_drafts": len(rejected),
        "prompt_tokens": total_in_tok,
        "completion_tokens": total_out_tok,
        "estimated_cost_usd": round(est_cost, 4),
        "max_cost_usd": max_cost_usd,
        "stopped_by_budget": stopped_by_budget,
    }
    (EVAL_DIR / f"{out_prefix}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    by_doc = Counter(r["evidence"][0]["doc_id"] if r["evidence"] else r["source_passage_id"].split("__")[0] for r in records)
    by_type = Counter(r["question_type"] for r in records)
    by_lang = Counter(r["language"] for r in records)
    by_split = Counter(r.get("split", "test") for r in records)
    ov_high = sum(1 for r in records if r["overlap_high"])

    stats_lines = [
        f"# Goldset Draft Stats (`{out_prefix}`)",
        "",
        f"- **Модель:** `{model}` | **Seed:** `{cfg.get('seed', 42)}` | **Prompt:** `{meta['prompt_version']}`",
        f"- **Сгенерировано (прошли проверку цитаты):** {len(records)} | **Отброшено:** {len(rejected)}",
        f"- **Разбиение (`split`):** dev={by_split.get('dev', 0)}, test={by_split.get('test', 0)}",
        f"- **Доля `overlap_high=true`:** {ov_high}/{len(records)} ({(ov_high / len(records) * 100):.1f}%)" if records else "- **overlap_high:** 0",
        f"- **Токены API:** input={total_in_tok}, output={total_out_tok} | **Оценка стоимости:** ~${est_cost:.4f}",
        "",
        "## По типам вопросов",
        "",
        "| question_type | count |",
        "|---|---:|",
    ] + [f"| `{k}` | {v} |" for k, v in sorted(by_type.items())] + [
        "",
        "## По языкам",
        "",
        "| language | count |",
        "|---|---:|",
    ] + [f"| `{k}` | {v} |" for k, v in sorted(by_lang.items())] + [
        "",
        "## По документам",
        "",
        "| doc_id | count |",
        "|---|---:|",
    ] + [f"| `{k}` | {v} |" for k, v in sorted(by_doc.items())]

    (EVAL_DIR / f"{out_prefix}_stats.md").write_text("\n".join(stats_lines) + "\n", encoding="utf-8")
    print(f"Saved {len(records)} drafts to {jsonl_path} (rejected={len(rejected)}, cost~${est_cost:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
