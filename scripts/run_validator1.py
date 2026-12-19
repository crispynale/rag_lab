"""Phase A: Programmatic checks + Validator 1 (gpt-6-luna) + blind Validator 2 batch export.

Never modifies eval/goldset_draft.jsonl. Writes to eval/validation/:
  - programmatic_checks.jsonl
  - validator1.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.secrets import get_openai_key_with_source
from scripts.screen_goldset import _call_json, verify_verbatim_quote

EVAL_DIR = ROOT / "eval"
VAL_DIR = EVAL_DIR / "validation"
DRAFT_PATH = EVAL_DIR / "goldset_draft.jsonl"
PASSAGES_PATH = EVAL_DIR / "passages_index.jsonl"
SEARCH_INDEX_PATH = EVAL_DIR / "corpus_search_index.jsonl"

BOILERPLATE_RE = re.compile(
    r"(?:номер\s+редакции|редакци[яи]\s+документа|код\s+документа|индекс\s+документа|"
    r"дата\s+утверждения|номер\s+протокола|edition\s+number|document\s+code|approval\s+date|minutes\s+no)",
    re.IGNORECASE,
)

ORG_OR_DOC_HINTS = [
    "aitu", "astana it", "казмунайгаз", "кмг", "kmg", "kazmunaygas",
    "самрук", "samruk", "kase", "бирж", "kegoc", "kegc", "кегок",
    "halyk", "халык", "qic", "казына капитал", "казахстан инжиниринг",
    "iitu", "муит", "kaznmu", "казнму", "zhetysu", "жетысу", "tau", "туран",
    "антикор", "агентств", "концепц", "кодекс", "положени", "инструкц",
    "политик", "policy", "code", "report", "доклад", "правил", "регламент",
    "университет", "university", "казну", "кбту", "kbtu", "ену", "enu",
    "satbayev", "kimep", "sdu", "kaspi", "fortebank", "air astana", "казпочт", "kazpost",
    "казатомпром", "bi group", "kcell", "beeline", "erg", "ктж", "ktz", "jusan",
]


def _check_language(question: str, declared: str) -> bool:
    cyr = len(re.findall(r"[а-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ]", question))
    lat = len(re.findall(r"[a-zA-Z]", question))
    if declared == "ru":
        return cyr >= 10 and cyr > lat
    if declared == "en":
        return lat >= 10 and lat > cyr
    return True


def _check_self_contained(question: str) -> bool:
    low = (question or "").lower()
    return any(h in low for h in ORG_OR_DOC_HINTS)


def run_programmatic_checks(
    drafts: List[Dict[str, Any]],
    passages: Dict[str, Dict[str, Any]],
    doc_texts: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for r in drafts:
        qid = r["q_id"]
        q = r["question"]
        lang_ok = _check_language(q, r.get("language", ""))
        self_ok = _check_self_contained(q)
        no_boiler = not bool(BOILERPLATE_RE.search(q))
        overlap_ok = not bool(r.get("overlap_high", False)) and float(r.get("lexical_overlap", 0.0)) <= 0.6

        quote_ok = True
        if r.get("answerable", True):
            evs = r.get("evidence") or []
            if not evs:
                quote_ok = False
            else:
                p1 = passages.get(r.get("source_passage_id") or "")
                p2 = passages.get(r.get("source_passage_id_2") or "")
                for idx, ev in enumerate(evs):
                    qt = ev.get("quote", "")
                    tp = p1 if idx == 0 else (p2 or p1)
                    in_p = bool(tp) and verify_verbatim_quote(qt, tp.get("text", ""))
                    in_doc = verify_verbatim_quote(qt, doc_texts.get(ev.get("doc_id", ""), ""))
                    if not (in_p or in_doc):
                        quote_ok = False

        passed = all([quote_ok, no_boiler, lang_ok, self_ok, overlap_ok])
        results[qid] = {
            "q_id": qid,
            "quote_verbatim_ok": quote_ok,
            "no_boilerplate_ok": no_boiler,
            "language_ok": lang_ok,
            "self_contained_ok": self_ok,
            "overlap_ok": overlap_ok,
            "all_passed": passed,
        }
    return results


V1_SYS_PROMPT = """You are an independent QA benchmark quality validator (Validator 1). Return ONLY valid JSON.
Evaluate the question strictly on these criteria:
1. For answerable questions:
   - Does short_answer follow UNAMBIGUOUSLY and COMPLETELY from the provided evidence quote(s) (no extra facts beyond the quote(s))?
   - Is the question unambiguous, self-contained (mentions organization or specific document/policy), and not overly generic?
   - Is it substantive (not title-page/edition/protocol boilerplate)?
   Verdict:
   - "accept": meets all criteria cleanly.
   - "revise": minor wording issue (e.g., short_answer slightly exceeds quote or question needs tightening) that can be fixed WITHOUT changing evidence quote(s). Provide revised_question and revised_short_answer.
   - "reject": fundamentally flawed, quote does not contain the answer, ambiguous, or boilerplate.
2. For unanswerable questions:
   - "accept": plausible, self-contained question that is genuinely unanswerable by the corpus (note: for out_of_corpus questions about external organizations, partial matches from OTHER organizations do NOT make it answerable).
   - "reject": actually answered by the corpus (e.g. yes-candidate answers it), nonsensical, or ambiguous.
3. Also evaluate each provided 'yes' alternative candidate (if any): does it answer THE EXACT SAME question (same organization/level — e.g. bachelor != master, same norm)?

Return JSON:
{
  "verdict": "accept" | "revise" | "reject",
  "reason": "<concise 1-sentence reason>",
  "revised_question": "<only if verdict=='revise', else ''>",
  "revised_short_answer": "<only if verdict=='revise', else ''>",
  "alt_verdicts": [{"chunk_id": str, "answers_same_question": bool, "reason": str}]
}"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run programmatic checks + Validator 1 + export blind V2 batches")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    args = parser.parse_args()

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    drafts = [json.loads(ln) for ln in DRAFT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    passages = {p["passage_id"]: p for p in [json.loads(ln) for ln in PASSAGES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]}
    doc_texts_acc: Dict[str, List[str]] = {}
    for ln in SEARCH_INDEX_PATH.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            u = json.loads(ln)
            doc_texts_acc.setdefault(u["doc_id"], []).append(u.get("text", ""))
    doc_texts = {k: "\n".join(v) for k, v in doc_texts_acc.items()}

    # 1. Programmatic checks
    prog = run_programmatic_checks(drafts, passages, doc_texts)
    with (VAL_DIR / "programmatic_checks.jsonl").open("w", encoding="utf-8") as f:
        for r in drafts:
            f.write(json.dumps(prog[r["q_id"]], ensure_ascii=False) + "\n")
    n_prog_ok = sum(1 for v in prog.values() if v["all_passed"])
    print(f"[prog] Programmatic checks: {n_prog_ok}/{len(drafts)} all_passed", flush=True)

    # 2. Export blind Validator 2 batches (ZERO Validator 1 info!)
    if args.scratch_dir:
        args.scratch_dir.mkdir(parents=True, exist_ok=True)
        blind_items = []
        for r in drafts:
            p1 = passages.get(r.get("source_passage_id") or "")
            p2 = passages.get(r.get("source_passage_id_2") or "")
            yes_cands = [
                {
                    "chunk_id": s.get("chunk_id"),
                    "doc_id": s.get("doc_id"),
                    "is_pair_doc": s.get("is_pair_doc"),
                    "quote": s.get("quote"),
                    "page": s.get("page"),
                }
                for s in ((r.get("screening") or {}).get("other_valid_sources") or [])
                if s.get("answers") == "yes"
            ]
            part_docs = sorted({
                s.get("doc_id")
                for s in ((r.get("screening") or {}).get("other_valid_sources") or [])
                if s.get("answers") == "partial"
            })
            blind_items.append({
                "q_id": r["q_id"],
                "type": r["question_type"],
                "ooc_kind": r.get("unanswerable_kind"),
                "lang": r["language"],
                "ans": r.get("answerable", True),
                "q": r["question"],
                "a": r.get("short_answer", ""),
                "ev": [{"doc_id": e.get("doc_id"), "quote": e.get("quote")} for e in (r.get("evidence") or [])],
                "p1_snip": (p1["text"][:450] if p1 else ""),
                "p2_snip": (p2["text"][:350] if p2 else ""),
                "yes_cands": yes_cands,
                "part_docs": part_docs,
                "prog_ok": prog[r["q_id"]]["all_passed"],
            })
        batch_size = 55
        for bi in range(0, len(blind_items), batch_size):
            bp = args.scratch_dir / f"v2_batch_{bi // batch_size + 1}.json"
            bp.write_text(json.dumps(blind_items[bi : bi + batch_size], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[v2-export] Exported {(len(blind_items) + batch_size - 1) // batch_size} blind batches to {args.scratch_dir}", flush=True)

    # 3. Validator 1 (gpt-6-luna)
    assert_budget_available(0.15)
    api_key, key_source = get_openai_key_with_source()
    print(f"ключ найден: {'да' if api_key else 'нет'}, источник: {key_source}", flush=True)
    if not api_key:
        raise RuntimeError("OpenAI API key not found")

    from openai import OpenAI  # type: ignore
    client = OpenAI(api_key=api_key, timeout=45)
    in_price, out_price = 0.10, 0.50
    lock = threading.Lock()
    usage = {"in_tok": 0, "out_tok": 0, "calls": 0}
    validated_at = datetime.now(timezone.utc).isoformat()

    def _validate_one(r: Dict[str, Any]) -> Dict[str, Any]:
        p1 = passages.get(r.get("source_passage_id") or "")
        p2 = passages.get(r.get("source_passage_id_2") or "")
        yes_cands = [
            s for s in ((r.get("screening") or {}).get("other_valid_sources") or [])
            if s.get("answers") == "yes"
        ]
        part_cands = [
            s for s in ((r.get("screening") or {}).get("other_valid_sources") or [])
            if s.get("answers") == "partial"
        ]
        ev_str = json.dumps(r.get("evidence") or [], ensure_ascii=False)
        yes_str = json.dumps(
            [{"chunk_id": s.get("chunk_id"), "doc_id": s.get("doc_id"), "is_pair_doc": s.get("is_pair_doc"), "quote": s.get("quote")} for s in yes_cands],
            ensure_ascii=False,
        )
        user_p = (
            f"q_id: {r['q_id']} | type: {r['question_type']} | unanswerable_kind: {r.get('unanswerable_kind')} | "
            f"language: {r['language']} | answerable: {r.get('answerable', True)}\n"
            f"Question: {r['question']}\n"
            f"Short answer: {r.get('short_answer', '')}\n"
            f"Evidence quote(s): {ev_str}\n"
            f"Source passage 1 snippet: {(p1['text'][:550] if p1 else '(none)')}\n"
            f"{'Source passage 2 snippet: ' + p2['text'][:450] + chr(10) if p2 else ''}"
            f"Screening YES candidates: {yes_str}\n"
            f"Screening PARTIAL docs count: {len(part_cands)} ({sorted({s.get('doc_id') for s in part_cands})})\n"
        )
        data, it, ot = _call_json(client, args.model, V1_SYS_PROMPT, user_p)
        with lock:
            usage["in_tok"] += it
            usage["out_tok"] += ot
            usage["calls"] += 1
        if not data or data.get("verdict") not in ("accept", "revise", "reject"):
            return {
                "q_id": r["q_id"],
                "validator": "validator1_gpt6luna",
                "verdict": "reject",
                "reason": "invalid_validator_json",
                "revised_question": "",
                "revised_short_answer": "",
                "alt_verdicts": [],
                "validated_at": validated_at,
            }
        return {
            "q_id": r["q_id"],
            "validator": "validator1_gpt6luna",
            "verdict": data["verdict"],
            "reason": str(data.get("reason") or "").strip(),
            "revised_question": str(data.get("revised_question") or "").strip(),
            "revised_short_answer": str(data.get("revised_short_answer") or "").strip(),
            "alt_verdicts": data.get("alt_verdicts") or [],
            "validated_at": validated_at,
        }

    v1_map: Dict[str, Dict[str, Any]] = {}
    print(f"[v1] Running Validator 1 ({args.model}) on {len(drafts)} questions with {args.workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_validate_one, r): r["q_id"] for r in drafts}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            v1_map[res["q_id"]] = res
            done += 1
            if done % 50 == 0 or done == len(drafts):
                print(f"  [v1] {done}/{len(drafts)} done", flush=True)

    with (VAL_DIR / "validator1.jsonl").open("w", encoding="utf-8") as f:
        for r in drafts:
            f.write(json.dumps(v1_map[r["q_id"]], ensure_ascii=False) + "\n")

    cost = (usage["in_tok"] / 1_000_000) * in_price + (usage["out_tok"] / 1_000_000) * out_price
    log_api_cost(
        phase="A",
        script="scripts/run_validator1.py",
        model=args.model,
        api_calls=usage["calls"],
        input_tokens=usage["in_tok"],
        output_tokens=usage["out_tok"],
        cost_usd=cost,
        note=f"Validator 1 on {len(drafts)} draft questions",
    )
    vc = {k: sum(1 for v in v1_map.values() if v["verdict"] == k) for k in ("accept", "revise", "reject")}
    print(f"[v1] Complete! verdicts={vc}, cost~${cost:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
