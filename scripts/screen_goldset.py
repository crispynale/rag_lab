"""Pre-review goldset screening: alternative evidence detection & quote-support check.

Two stages (automatically orchestrated when run from .venv, or runnable individually):
  1. --stage retrieve (runs in .venv-retrieval on GPU):
     For each question in eval/goldset_draft.jsonl:
       - retrieves top-10 corpus chunks via hybrid_rrf_bge on c22_pymupdf_text_recursive_400_60_t1,
         excluding chunks that already match the question's reference evidence quote(s);
       - if the question's doc has a parallel_group partner doc, adds top-3 chunks of the
         partner doc by cross-lingual e5 cosine similarity (marked is_pair_doc=True);
       - deduplicates by chunk_id and saves top-6 candidates per question.
  2. --stage llm (runs in .venv with OpenAI key from rag_lab/secrets.py):
     - Part 1: evaluates up to 6 candidates per question with gpt-6-luna (JSON) for
       answers ("yes"|"partial"|"no") + verbatim quote (<=30 words), programmatically
       verifying verbatim substring match (otherwise forcing answers="no").
     - Part 2: for answerable questions, checks whether short_answer follows strictly
       from the reference evidence quote(s) (supported: "yes"|"partial"|"no", reason).
     - Writes screening, possible_alt_evidence, answer_found_elsewhere, support_check,
       and quote_support_weak back into eval/goldset_draft.jsonl (never auto-accepting
       or modifying reference quotes), plus eval/screening_stats.md & eval/screening_meta.json.

Usage:
    .venv\\Scripts\\python.exe scripts/screen_goldset.py --max-cost-usd 1.5
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.matching import chunk_matches_evidence

EVAL_DIR = ROOT / "eval"
DRAFT_PATH = EVAL_DIR / "goldset_draft.jsonl"
CANDIDATES_PATH = EVAL_DIR / "screening_candidates.json"
INGEST_RUN_ID = "c22_pymupdf_text_recursive_400_60_t1"
RETRIEVAL_CFG_REL = "configs/retrieval/hybrid_rrf_bge.yaml"


def _norm_ws_lower(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def verify_verbatim_quote(quote: str, chunk_text: str) -> bool:
    """Programmatically verify quote is a verbatim substring of chunk_text (normalized whitespace & case)."""
    q = _norm_ws_lower(quote)
    if not q:
        return False
    return q in _norm_ws_lower(chunk_text)


def chunk_contains_reference_evidence(chunk: Dict[str, Any], question_rec: Dict[str, Any]) -> bool:
    """Return True if chunk contains any of the question's reference evidence quotes."""
    for ev in question_rec.get("evidence") or []:
        if chunk_matches_evidence(chunk, ev):
            return True
        # Also exclude exact normalized quote match in the same doc regardless of page tolerance
        if chunk.get("doc_id") == ev.get("doc_id") and verify_verbatim_quote(ev.get("quote", ""), chunk.get("text", "")):
            return True
    return False


def deduplicate_candidates(
    hybrid_hits: List[Dict[str, Any]],
    pair_hits: List[Dict[str, Any]],
    question_rec: Dict[str, Any],
    max_candidates: int = 6,
) -> List[Dict[str, Any]]:
    """Combine hybrid_hits (excluding reference evidence) and pair_hits (is_pair_doc=True), deduplicate, return <= max_candidates.

    If pair_hits are present, they are prioritized first (up to 3) so cross-lingual parallel docs
    are guaranteed to be evaluated within the 6-candidate budget, while preserving deduplication.
    """
    pair_ids = {h["chunk_id"] for h in pair_hits}
    ordered: List[Dict[str, Any]] = []
    seen = set()

    # 1. Include partner-doc top-3 first (if any), excluding reference evidence
    for h in pair_hits[:3]:
        cid = h["chunk_id"]
        if cid in seen:
            continue
        if chunk_contains_reference_evidence(h, question_rec):
            continue
        item = dict(h)
        item["is_pair_doc"] = True
        ordered.append(item)
        seen.add(cid)

    # 2. Fill remaining slots up to max_candidates from hybrid_rrf_bge top-10
    for h in hybrid_hits:
        if len(ordered) >= max_candidates:
            break
        cid = h["chunk_id"]
        if cid in seen:
            continue
        if chunk_contains_reference_evidence(h, question_rec):
            continue
        item = dict(h)
        item["is_pair_doc"] = cid in pair_ids or bool(item.get("is_pair_doc", False))
        ordered.append(item)
        seen.add(cid)

    return ordered[:max_candidates]


def _load_parallel_map() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Returns (doc_id -> partner_doc_id, doc_id -> parallel_group)."""
    groups: Dict[str, List[str]] = {}
    doc_to_group: Dict[str, str] = {}
    manifest = ROOT / "corpus" / "manifest.csv"
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().lower() != "active":
                continue
            did = row["doc_id"].strip()
            pg = (row.get("parallel_group") or "").strip()
            if pg:
                groups.setdefault(pg, []).append(did)
                doc_to_group[did] = pg
    pair_map: Dict[str, str] = {}
    for members in groups.values():
        if len(members) >= 2:
            for d in members:
                others = [m for m in members if m != d]
                if others:
                    pair_map[d] = others[0]
    return pair_map, doc_to_group


def _question_primary_doc(rec: Dict[str, Any]) -> str:
    if rec.get("evidence"):
        return str(rec["evidence"][0].get("doc_id", ""))
    sp = str(rec.get("source_passage_id") or "")
    return sp.split("__")[0] if "__" in sp else sp


def run_retrieve_stage(draft_path: Path, out_candidates_path: Path) -> None:
    """Runs inside .venv-retrieval (GPU) to gather deduplicated top-6 candidates per question."""
    import numpy as np
    from rag_lab.retrieval.dense_index import format_e5_query
    from rag_lab.retrieval.search import RetrievalEngine

    rcfg = yaml.safe_load((ROOT / RETRIEVAL_CFG_REL).read_text(encoding="utf-8"))
    engine = RetrievalEngine(INGEST_RUN_ID, rcfg)
    chunk_by_id = {c["chunk_id"]: c for c in engine.chunks}

    # Index chunk positions by doc_id for fast partner-doc e5 similarity
    doc_chunk_indices: Dict[str, List[int]] = {}
    for idx, ch in enumerate(engine.chunks):
        doc_chunk_indices.setdefault(ch["doc_id"], []).append(idx)

    pair_map, doc_to_group = _load_parallel_map()
    drafts = [json.loads(ln) for ln in draft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[retrieve] Gathering candidates for {len(drafts)} questions via {INGEST_RUN_ID} + hybrid_rrf_bge...", flush=True)

    all_candidates: Dict[str, List[Dict[str, Any]]] = {}
    for i, rec in enumerate(drafts, start=1):
        q_text = rec["question"]
        qid = rec["q_id"]
        doc_id = _question_primary_doc(rec)
        partner_doc = pair_map.get(doc_id)

        # 1. Top-10 corpus hits via hybrid_rrf_bge (fetch 20 so after excluding ref chunks we still have >=10)
        raw_hits, _ = engine.search(q_text, top_k=20)
        hybrid_list: List[Dict[str, Any]] = []
        for h in raw_hits:
            ch = chunk_by_id[h["chunk_id"]]
            if chunk_contains_reference_evidence(ch, rec):
                continue
            hybrid_list.append({
                "chunk_id": ch["chunk_id"],
                "doc_id": ch["doc_id"],
                "page": ch.get("page_start"),
                "section_index": ch.get("section_index"),
                "paragraph_range": ch.get("paragraph_range"),
                "text": ch["text"],
                "score": h["score"],
                "is_pair_doc": ch["doc_id"] == partner_doc,
            })
            if len(hybrid_list) >= 10:
                break

        # 2. If partner_doc exists, top-3 chunks of partner_doc by e5 cosine similarity to question
        pair_list: List[Dict[str, Any]] = []
        if partner_doc and partner_doc in doc_chunk_indices and engine.dense is not None:
            q_vec = engine.dense.encoder.encode(
                [format_e5_query(q_text, engine.dense.model_name)],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0]
            p_idxs = doc_chunk_indices[partner_doc]
            p_embs = engine.dense.embeddings[p_idxs]
            sims = np.dot(p_embs, q_vec)
            top_local = np.argsort(-sims)[:3]
            for li in top_local:
                ch = engine.chunks[p_idxs[int(li)]]
                pair_list.append({
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "page": ch.get("page_start"),
                    "section_index": ch.get("section_index"),
                    "paragraph_range": ch.get("paragraph_range"),
                    "text": ch["text"],
                    "score": float(sims[int(li)]),
                    "is_pair_doc": True,
                })

        cands = deduplicate_candidates(hybrid_list, pair_list, rec, max_candidates=6)
        all_candidates[qid] = cands
        if i % 40 == 0 or i == len(drafts):
            print(f"  [retrieve] {i}/{len(drafts)} done", flush=True)

    out_candidates_path.write_text(
        json.dumps(
            {
                "ingest_run_id": INGEST_RUN_ID,
                "retrieval_config": "hybrid_rrf_bge",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "candidates": all_candidates,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[retrieve] Saved candidates -> {out_candidates_path}", flush=True)


def _call_json(client, model: str, system_prompt: str, user_prompt: str) -> Tuple[Optional[Dict[str, Any]], int, int]:
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if not model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        kwargs["temperature"] = 0.0
    resp = client.chat.completions.create(**kwargs)
    raw = (resp.choices[0].message.content or "").strip()
    usage = getattr(resp, "usage", None)
    in_t = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_t = int(getattr(usage, "completion_tokens", 0) or 0)
    try:
        return json.loads(raw), in_t, out_t
    except json.JSONDecodeError:
        return None, in_t, out_t


CANDIDATE_SYS_PROMPT = (
    "You are a strict RAG evaluation auditor. Return ONLY valid JSON with no extra text.\n"
    'Schema: {"answers": "yes" | "partial" | "no", "quote": "<exact verbatim substring from chunk <=30 words, or empty string>"}.\n'
    "Rules:\n"
    "- 'yes': the chunk directly and sufficiently answers the question.\n"
    "- 'partial': the chunk provides partial or incomplete evidence relevant to answering the question.\n"
    "- 'no': the chunk does NOT answer the question.\n"
    "- If answers is 'yes' or 'partial', quote MUST be an EXACT verbatim substring copied from the chunk (<=30 words). If 'no', quote MUST be ''."
)

SUPPORT_SYS_PROMPT = (
    "You are a strict RAG faithfulness auditor. Return ONLY valid JSON with no extra text.\n"
    'Schema: {"supported": "yes" | "partial" | "no", "reason": "<one concise sentence>", "non_contributing_quotes": [<1-based indices of quotes that do not contribute, or empty list>]}.\n'
    "Rule: judge ONLY whether short_answer follows COMPLETELY from the provided quote(s) alone, without outside knowledge."
)


def run_llm_stage(
    draft_path: Path,
    candidates_path: Path,
    model: str = "gpt-6-luna",
    max_cost_usd: float = 1.5,
    in_price: float = 0.10,
    out_price: float = 0.50,
    max_workers: int = 12,
) -> None:
    from openai import OpenAI  # type: ignore
    from rag_lab.secrets import get_openai_key_with_source

    api_key, key_source = get_openai_key_with_source()
    print(f"ключ найден: {'да' if api_key else 'нет'}, источник: {key_source}", flush=True)
    if not api_key:
        raise RuntimeError("OpenAI API key not found via rag_lab/secrets.py")

    cand_blob = json.loads(candidates_path.read_text(encoding="utf-8"))
    cand_map: Dict[str, List[Dict[str, Any]]] = cand_blob["candidates"]
    drafts = [json.loads(ln) for ln in draft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pair_map, doc_to_group = _load_parallel_map()

    client = OpenAI(api_key=api_key, timeout=45)
    # Fast preflight check before spawning 1,300+ tasks
    try:
        _call_json(client, model, 'Return JSON: {"ok": true}', "ping")
    except Exception as exc:
        cause = f" ({type(exc.__cause__).__name__}: {str(exc.__cause__)[:160]})" if exc.__cause__ else ""
        raise RuntimeError(
            f"OpenAI API preflight failed: {type(exc).__name__}: {str(exc)[:180]}{cause}. "
            "Candidates are already saved in eval/screening_candidates.json; re-run with --stage llm once API connectivity is restored."
        ) from exc

    lock = threading.Lock()
    state = {"in_tok": 0, "out_tok": 0, "calls": 0, "stopped": False}
    screened_at = datetime.now(timezone.utc).isoformat()

    def _budget_ok() -> bool:
        with lock:
            cost = (state["in_tok"] / 1_000_000) * in_price + (state["out_tok"] / 1_000_000) * out_price
            if cost >= max_cost_usd:
                state["stopped"] = True
                return False
            return True

    def _add_usage(it: int, ot: int) -> None:
        with lock:
            state["in_tok"] += it
            state["out_tok"] += ot
            state["calls"] += 1

    def _eval_candidate(rec: Dict[str, Any], cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not _budget_ok():
            return None
        if rec.get("answerable", True):
            user_p = (
                f"Question: {rec['question']}\n"
                f"Reference short_answer: {rec.get('short_answer', '')}\n\n"
                f"Does this chunk answer the question (fully='yes', partially='partial', or 'no')?\n"
                f"--- CHUNK ({cand['doc_id']}) ---\n{cand['text']}"
            )
        else:
            user_p = (
                f"Question: {rec['question']}\n\n"
                f"Содержится ли в этом фрагменте ответ на вопрос? ('yes', 'partial', or 'no')\n"
                f"--- CHUNK ({cand['doc_id']}) ---\n{cand['text']}"
            )
        try:
            data, it, ot = _call_json(client, model, CANDIDATE_SYS_PROMPT, user_p)
            _add_usage(it, ot)
        except Exception:
            return None
        if not data:
            return None
        ans = str(data.get("answers", "no")).strip().lower()
        quote = str(data.get("quote", "")).strip()
        if ans not in ("yes", "partial"):
            return None
        if not verify_verbatim_quote(quote, cand["text"]):
            return None
        entry: Dict[str, Any] = {
            "doc_id": cand["doc_id"],
            "chunk_id": cand["chunk_id"],
            "answers": ans,
            "quote": quote,
            "is_pair_doc": bool(cand.get("is_pair_doc", False)),
        }
        if cand.get("page") is not None:
            entry["page"] = cand["page"]
        else:
            entry["section_index"] = cand.get("section_index")
            entry["paragraph_range"] = cand.get("paragraph_range")
        return entry

    def _eval_support(rec: Dict[str, Any]) -> Dict[str, Any]:
        if not _budget_ok():
            return {"supported": "unknown", "reason": "stopped_by_budget", "non_contributing_quotes": []}
        evs = rec.get("evidence") or []
        quotes_block = "\n".join(f"Quote {i + 1}: {e.get('quote', '')}" for i, e in enumerate(evs))
        extra = (
            " This is a multi_section question with 2 quotes: evaluate both together AND list in "
            "non_contributing_quotes any quote index (1 or 2) that does not contribute to answering the question."
            if rec.get("question_type") == "multi_section"
            else ""
        )
        user_p = (
            f"Следует ли краткий ответ полностью из этой цитаты (только из неё, без других знаний)?{extra}\n\n"
            f"Question: {rec['question']}\n"
            f"Short answer: {rec.get('short_answer', '')}\n"
            f"{quotes_block}"
        )
        try:
            data, it, ot = _call_json(client, model, SUPPORT_SYS_PROMPT, user_p)
            _add_usage(it, ot)
        except Exception as exc:
            return {"supported": "unknown", "reason": f"api_error:{type(exc).__name__}", "non_contributing_quotes": []}
        if not data:
            return {"supported": "no", "reason": "invalid_json", "non_contributing_quotes": []}
        sup = str(data.get("supported", "no")).strip().lower()
        if sup not in ("yes", "partial", "no"):
            sup = "partial"
        return {
            "supported": sup,
            "reason": str(data.get("reason", "")).strip(),
            "non_contributing_quotes": data.get("non_contributing_quotes") or [],
        }

    # Build flat task list for parallel execution
    cand_results: Dict[str, List[Dict[str, Any]]] = {r["q_id"]: [] for r in drafts}
    support_results: Dict[str, Dict[str, Any]] = {}

    print(f"[llm] Running Part 1 (candidate screening) & Part 2 (support check) with {max_workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for rec in drafts:
            qid = rec["q_id"]
            for c in cand_map.get(qid, [])[:6]:
                futs[pool.submit(_eval_candidate, rec, c)] = ("cand", qid)
            if rec.get("answerable", True):
                futs[pool.submit(_eval_support, rec)] = ("sup", qid)

        done_cnt = 0
        total_futs = len(futs)
        for fut in as_completed(futs):
            kind, qid = futs[fut]
            res = fut.result()
            if kind == "cand" and res is not None:
                cand_results[qid].append(res)
            elif kind == "sup" and res is not None:
                support_results[qid] = res
            done_cnt += 1
            if done_cnt % 150 == 0 or done_cnt == total_futs:
                with lock:
                    c_usd = (state["in_tok"] / 1_000_000) * in_price + (state["out_tok"] / 1_000_000) * out_price
                print(f"  [llm] {done_cnt}/{total_futs} tasks done (cost~${c_usd:.4f})", flush=True)

    # Merge into draft records WITHOUT altering reference quotes or review_status
    for rec in drafts:
        qid = rec["q_id"]
        others = cand_results.get(qid, [])
        # Sort yes before partial, pair_doc first
        others.sort(key=lambda x: (0 if x["answers"] == "yes" else 1, 0 if x["is_pair_doc"] else 1))
        rec["screening"] = {
            "other_valid_sources": others,
            "screened_at": screened_at,
            "model": model,
            "retrieval_config": f"{INGEST_RUN_ID} + hybrid_rrf_bge",
        }
        if rec.get("answerable", True):
            rec["possible_alt_evidence"] = len(others) > 0
            rec["answer_found_elsewhere"] = False
            sc = support_results.get(qid)
            if sc:
                rec["support_check"] = sc
                rec["quote_support_weak"] = sc.get("supported") in ("partial", "no")
            else:
                rec["quote_support_weak"] = False
        else:
            rec["possible_alt_evidence"] = False
            rec["answer_found_elsewhere"] = len(others) > 0
            rec["quote_support_weak"] = False

    with draft_path.open("w", encoding="utf-8") as f:
        for r in drafts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    est_cost = (state["in_tok"] / 1_000_000) * in_price + (state["out_tok"] / 1_000_000) * out_price
    meta = {
        "screened_at": screened_at,
        "model": model,
        "ingest_run_id": INGEST_RUN_ID,
        "retrieval_config": "hybrid_rrf_bge",
        "total_questions": len(drafts),
        "api_calls": state["calls"],
        "prompt_tokens": state["in_tok"],
        "completion_tokens": state["out_tok"],
        "estimated_cost_usd": round(est_cost, 4),
        "max_cost_usd": max_cost_usd,
        "stopped_by_budget": state["stopped"],
        "flags": {
            "possible_alt_evidence": sum(1 for r in drafts if r.get("possible_alt_evidence")),
            "answer_found_elsewhere": sum(1 for r in drafts if r.get("answer_found_elsewhere")),
            "quote_support_weak": sum(1 for r in drafts if r.get("quote_support_weak")),
        },
    }
    (EVAL_DIR / "screening_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Detailed stats markdown
    by_type_alt = Counter(r["question_type"] for r in drafts if r.get("possible_alt_evidence"))
    by_type_unans = Counter(r["question_type"] for r in drafts if r.get("answer_found_elsewhere"))
    by_type_weak = Counter(r["question_type"] for r in drafts if r.get("quote_support_weak"))
    by_lang_alt = Counter(r["language"] for r in drafts if r.get("possible_alt_evidence"))
    by_lang_unans = Counter(r["language"] for r in drafts if r.get("answer_found_elsewhere"))
    by_lang_weak = Counter(r["language"] for r in drafts if r.get("quote_support_weak"))
    by_pg_alt = Counter(doc_to_group.get(_question_primary_doc(r), "none") for r in drafts if r.get("possible_alt_evidence"))
    by_pg_unans = Counter(doc_to_group.get(_question_primary_doc(r), "none") for r in drafts if r.get("answer_found_elsewhere"))
    by_pg_weak = Counter(doc_to_group.get(_question_primary_doc(r), "none") for r in drafts if r.get("quote_support_weak"))

    lines = [
        "# Goldset Screening Stats (v1.1)",
        "",
        f"- **Вопросов проверено:** {len(drafts)} | **Вызовов API:** {state['calls']} | **Токены:** in={state['in_tok']}, out={state['out_tok']} | **Стоимость:** ~${est_cost:.4f}",
        f"- **`possible_alt_evidence=true`:** {meta['flags']['possible_alt_evidence']}",
        f"- **`answer_found_elsewhere=true`:** {meta['flags']['answer_found_elsewhere']}",
        f"- **`quote_support_weak=true`:** {meta['flags']['quote_support_weak']}",
        "",
        "## По типам вопросов",
        "",
        "| question_type | possible_alt_evidence | answer_found_elsewhere | quote_support_weak |",
        "|---|---:|---:|---:|",
    ]
    for qt in sorted({r["question_type"] for r in drafts}):
        lines.append(f"| `{qt}` | {by_type_alt[qt]} | {by_type_unans[qt]} | {by_type_weak[qt]} |")

    lines.extend([
        "",
        "## По языкам",
        "",
        "| language | possible_alt_evidence | answer_found_elsewhere | quote_support_weak |",
        "|---|---:|---:|---:|",
    ])
    for lg in sorted({r["language"] for r in drafts}):
        lines.append(f"| `{lg}` | {by_lang_alt[lg]} | {by_lang_unans[lg]} | {by_lang_weak[lg]} |")

    lines.extend([
        "",
        "## По `parallel_group`",
        "",
        "| parallel_group | possible_alt_evidence | answer_found_elsewhere | quote_support_weak |",
        "|---|---:|---:|---:|",
    ])
    for pg in sorted(set(by_pg_alt) | set(by_pg_unans) | set(by_pg_weak)):
        lines.append(f"| `{pg}` | {by_pg_alt[pg]} | {by_pg_unans[pg]} | {by_pg_weak[pg]} |")

    (EVAL_DIR / "screening_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[llm] Screening complete! alt={meta['flags']['possible_alt_evidence']}, "
        f"unans_found={meta['flags']['answer_found_elsewhere']}, "
        f"weak={meta['flags']['quote_support_weak']}, cost~${est_cost:.4f}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen goldset_draft.jsonl for alt evidence & quote support")
    parser.add_argument("--stage", choices=["all", "retrieve", "llm"], default="all")
    parser.add_argument("--draft", type=Path, default=DRAFT_PATH)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--max-cost-usd", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    if args.stage == "retrieve":
        run_retrieve_stage(args.draft, args.candidates)
        return 0
    if args.stage == "llm":
        run_llm_stage(args.draft, args.candidates, model=args.model, max_cost_usd=args.max_cost_usd, max_workers=args.workers)
        return 0

    # stage == "all": run retrieve in .venv-retrieval, then llm in current (.venv)
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    subprocess.run(
        [str(ret_py), str(Path(__file__).resolve()), "--stage", "retrieve", "--draft", str(args.draft), "--candidates", str(args.candidates)],
        cwd=str(ROOT),
        check=True,
    )
    run_llm_stage(args.draft, args.candidates, model=args.model, max_cost_usd=args.max_cost_usd, max_workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
