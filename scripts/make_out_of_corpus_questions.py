"""Generate & screen 25 out-of-corpus unanswerable questions (15 RU, 10 EN) and append to eval/goldset_draft.jsonl.

Usage:
    .venv\\Scripts\\python.exe scripts/make_out_of_corpus_questions.py --max-cost-usd 0.5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.screen_goldset import (
    CANDIDATE_SYS_PROMPT,
    INGEST_RUN_ID,
    RETRIEVAL_CFG_REL,
    _call_json,
    verify_verbatim_quote,
)

EVAL_DIR = ROOT / "eval"
DRAFT_PATH = EVAL_DIR / "goldset_draft.jsonl"
SEARCH_INDEX_PATH = EVAL_DIR / "corpus_search_index.jsonl"
OOC_CANDS_PATH = EVAL_DIR / "ooc_screening_candidates.json"
PROMPT_VERSION = "ooc_v1"


def normalize_for_org_search(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def org_name_in_corpus(org_names: List[str], normalized_corpus: str) -> Optional[str]:
    """Return the matched org name/alias if any appears in normalized_corpus (word-bounded), else None."""
    for name in org_names:
        n = normalize_for_org_search(name)
        if not n or len(n) < 2:
            continue
        pattern = r"(?<![a-zA-Zа-яёА-ЯЁ0-9])" + re.escape(n) + r"(?![a-zA-Zа-яёА-ЯЁ0-9])"
        if re.search(pattern, normalized_corpus):
            return name
    return None


def _load_active_source_orgs() -> List[str]:
    orgs = set()
    with (ROOT / "corpus" / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().lower() == "active":
                org = (row.get("source_org") or "").strip()
                if org:
                    orgs.add(org)
    return sorted(orgs)


def _load_normalized_corpus_text() -> str:
    parts = []
    if SEARCH_INDEX_PATH.exists():
        for ln in SEARCH_INDEX_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                parts.append(json.loads(ln).get("text", ""))
    return normalize_for_org_search("\n".join(parts))


def _retrieve_ooc_candidates(ooc_items: List[Dict[str, Any]], out_path: Path) -> None:
    """Run hybrid_rrf_bge on c22_pymupdf_text_recursive_400_60_t1 inside .venv-retrieval."""
    tmp_in = EVAL_DIR / "_tmp_ooc_queries.json"
    tmp_in.write_text(json.dumps(ooc_items, ensure_ascii=False), encoding="utf-8")
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    subprocess.run(
        [str(ret_py), str(Path(__file__).resolve()), "--retrieve-only", str(tmp_in), str(out_path)],
        cwd=str(ROOT),
        check=True,
    )
    if tmp_in.exists():
        tmp_in.unlink()


def _run_retrieve_only(in_json: Path, out_json: Path) -> None:
    from rag_lab.retrieval.search import RetrievalEngine

    items = json.loads(in_json.read_text(encoding="utf-8"))
    rcfg = yaml.safe_load((ROOT / RETRIEVAL_CFG_REL).read_text(encoding="utf-8"))
    engine = RetrievalEngine(INGEST_RUN_ID, rcfg)
    chunk_by_id = {c["chunk_id"]: c for c in engine.chunks}

    cand_map: Dict[str, List[Dict[str, Any]]] = {}
    for rec in items:
        hits, _ = engine.search(rec["question"], top_k=6)
        cands = []
        for h in hits[:6]:
            ch = chunk_by_id[h["chunk_id"]]
            cands.append({
                "chunk_id": ch["chunk_id"],
                "doc_id": ch["doc_id"],
                "page": ch.get("page_start"),
                "section_index": ch.get("section_index"),
                "paragraph_range": ch.get("paragraph_range"),
                "text": ch["text"],
                "score": h["score"],
                "is_pair_doc": False,
            })
        cand_map[rec["q_id"]] = cands

    out_json.write_text(json.dumps({"candidates": cand_map}, ensure_ascii=False), encoding="utf-8")
    print(f"[ooc-retrieve] Retrieved top-6 candidates for {len(items)} questions -> {out_json}", flush=True)


GEN_SYS_PROMPT = """You create realistic out-of-corpus unanswerable evaluation questions for a corporate/university RAG benchmark in Kazakhstan.
Return ONLY valid JSON with key "questions": a list of objects:
{
  "questions": [
    {
      "question": "<natural question naming the organization and policy/document>",
      "language": "ru" | "en",
      "organization": "<main organization name as written in the question>",
      "org_aliases": ["<short alias or Russian/English equivalent>"]
    }
  ]
}
Rules:
1. EVERY organization MUST be a real Kazakhstan university, bank, telecom, airline, or company that is NOT in the forbidden list below.
2. NEVER mention any organization from the forbidden list.
3. Ask realistic employee or student questions about internal policies: academic policy, anti-corruption policy, HR policy, procurement rules, scholarship/attendance/grading rules, compliance/gift limits, etc.
4. Make questions natural, specific, and self-contained."""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate & screen 25 out-of-corpus unanswerable questions")
    parser.add_argument("--retrieve-only", nargs=2, metavar=("IN_JSON", "OUT_JSON"), default=None)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cost-usd", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.retrieve_only:
        _run_retrieve_only(Path(args.retrieve_only[0]), Path(args.retrieve_only[1]))
        return 0

    from openai import OpenAI  # type: ignore
    from rag_lab.secrets import get_openai_key_with_source

    api_key, key_source = get_openai_key_with_source()
    print(f"ключ найден: {'да' if api_key else 'нет'}, источник: {key_source}", flush=True)
    if not api_key:
        raise RuntimeError("OpenAI API key not found via rag_lab/secrets.py")

    forbidden_orgs = _load_active_source_orgs()
    norm_corpus = _load_normalized_corpus_text()
    client = OpenAI(api_key=api_key, timeout=45)

    in_price, out_price = 0.10, 0.50
    total_in, total_out, api_calls = 0, 0, 0

    # Ask for 21 RU + 14 EN = 35 candidates so after programmatic corpus check we have >= 15 RU + 10 EN
    user_prompt = (
        f"Forbidden organizations already in our corpus (DO NOT use any of these or their abbreviations/affiliates):\n"
        f"{json.dumps(forbidden_orgs, ensure_ascii=False)}\n\n"
        f"Generate 35 diverse out-of-corpus questions: 21 in Russian (language='ru') and 14 in English (language='en').\n"
        f"Use well-known Kazakhstan organizations NOT in the list above, such as: "
        f"КазНУ им. аль-Фараби / Al-Farabi KazNU, КБТУ / KBTU, ЕНУ им. Л.Н. Гумилёва / ENU, "
        f"Satbayev University, KIMEP University, SDU University, Narxoz University, MNU (Maqsut Narikbayev University), "
        f"Kaspi.kz / Kaspi Bank, ForteBank, Jusan Bank / Alatau City Bank, Air Astana, Казахтелеком / Kazakhtelecom, "
        f"Казпочта / Kazpost, Казатомпром / Kazatomprom, BI Group, Kcell, Beeline Казахстан, ERG Kazakhstan, ҚТЖ / KTZ.\n"
        f"Each question must explicitly name the organization and ask about a concrete internal policy rule."
    )

    print("[ooc] Generating candidate out-of-corpus questions...", flush=True)
    data, it, ot = _call_json(client, args.model, GEN_SYS_PROMPT, user_prompt)
    total_in += it
    total_out += ot
    api_calls += 1
    if not data or not isinstance(data.get("questions"), list):
        raise RuntimeError("Failed to generate out-of-corpus questions JSON")

    raw_qs = data["questions"]
    kept_ru: List[Dict[str, Any]] = []
    kept_en: List[Dict[str, Any]] = []
    filtered_out: List[Dict[str, Any]] = []

    for item in raw_qs:
        q_txt = str(item.get("question") or "").strip()
        lang = str(item.get("language") or "").strip().lower()
        org = str(item.get("organization") or "").strip()
        aliases = [str(a).strip() for a in (item.get("org_aliases") or []) if str(a).strip()]
        if not q_txt or lang not in ("ru", "en") or not org:
            continue
        hit = org_name_in_corpus([org] + aliases, norm_corpus)
        if hit is not None:
            filtered_out.append({"question": q_txt, "organization": org, "matched_in_corpus": hit})
            continue
        if lang == "ru" and len(kept_ru) < 15:
            kept_ru.append({"question": q_txt, "language": "ru", "organization": org, "org_aliases": aliases})
        elif lang == "en" and len(kept_en) < 10:
            kept_en.append({"question": q_txt, "language": "en", "organization": org, "org_aliases": aliases})

    selected = kept_ru + kept_en
    print(
        f"[ooc] Proposed={len(raw_qs)}, filtered_in_corpus={len(filtered_out)}, "
        f"kept={len(selected)} (ru={len(kept_ru)}, en={len(kept_en)})",
        flush=True,
    )

    # Load existing draft to get next q_id (never alter existing records)
    existing = [json.loads(ln) for ln in DRAFT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    max_num = 0
    for r in existing:
        m = re.match(r"q_(\d+)$", str(r.get("q_id", "")))
        if m:
            max_num = max(max_num, int(m.group(1)))

    created_at = datetime.now(timezone.utc).isoformat()
    ooc_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(selected, start=1):
        qid = f"q_{max_num + idx:04d}"
        ooc_records.append({
            "q_id": qid,
            "question": item["question"],
            "language": item["language"],
            "question_type": "unanswerable",
            "unanswerable_kind": "out_of_corpus",
            "target_organization": item["organization"],
            "answerable": False,
            "short_answer": "",
            "evidence": [],
            "source_passage_id": None,
            "source_passage_id_2": None,
            "pair_doc_id": None,
            "overlap_high": False,
            "lexical_overlap": 0.0,
            "generator_model": args.model,
            "prompt_version": PROMPT_VERSION,
            "created_at": created_at,
            "review_status": "pending",
        })

    # Assign deterministic stratified split (dev 30% / test 70%) by language using same hash(seed, q_id)
    for lang_val in ("ru", "en"):
        grp = [r for r in ooc_records if r["language"] == lang_val]
        grp.sort(key=lambda x: hashlib.sha256(f"{args.seed}:{x['q_id']}".encode("utf-8")).hexdigest())
        n_dev = round(len(grp) * 0.30)
        for i_g, rec in enumerate(grp):
            rec["split"] = "dev" if i_g < n_dev else "test"

    # Standard screening: retrieve top-6 via hybrid_rrf_bge on c22_pymupdf_text_recursive_400_60_t1
    _retrieve_ooc_candidates(ooc_records, OOC_CANDS_PATH)
    cand_map: Dict[str, List[Dict[str, Any]]] = json.loads(OOC_CANDS_PATH.read_text(encoding="utf-8"))["candidates"]

    lock = threading.Lock()
    state = {"in_tok": total_in, "out_tok": total_out, "calls": api_calls, "stopped": False}

    def _eval_cand(rec: Dict[str, Any], cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with lock:
            cost = (state["in_tok"] / 1_000_000) * in_price + (state["out_tok"] / 1_000_000) * out_price
            if cost >= args.max_cost_usd:
                state["stopped"] = True
                return None
        user_p = (
            f"Question: {rec['question']}\n\n"
            f"Содержится ли в этом фрагменте ответ на вопрос? ('yes', 'partial', or 'no')\n"
            f"--- CHUNK ({cand['doc_id']}) ---\n{cand['text']}"
        )
        try:
            res, it2, ot2 = _call_json(client, args.model, CANDIDATE_SYS_PROMPT, user_p)
            with lock:
                state["in_tok"] += it2
                state["out_tok"] += ot2
                state["calls"] += 1
        except Exception:
            return None
        if not res:
            return None
        ans = str(res.get("answers", "no")).strip().lower()
        quote = str(res.get("quote", "")).strip()
        if ans not in ("yes", "partial") or not verify_verbatim_quote(quote, cand["text"]):
            return None
        entry: Dict[str, Any] = {
            "doc_id": cand["doc_id"],
            "chunk_id": cand["chunk_id"],
            "answers": ans,
            "quote": quote,
            "is_pair_doc": False,
        }
        if cand.get("page") is not None:
            entry["page"] = cand["page"]
        else:
            entry["section_index"] = cand.get("section_index")
            entry["paragraph_range"] = cand.get("paragraph_range")
        return entry

    found_map: Dict[str, List[Dict[str, Any]]] = {r["q_id"]: [] for r in ooc_records}
    print(f"[ooc] Screening {len(ooc_records)} out-of-corpus questions against top-6 corpus chunks...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for rec in ooc_records:
            for c in cand_map.get(rec["q_id"], [])[:6]:
                futs[pool.submit(_eval_cand, rec, c)] = rec["q_id"]
        for fut in as_completed(futs):
            qid = futs[fut]
            r = fut.result()
            if r is not None:
                found_map[qid].append(r)

    screened_at = datetime.now(timezone.utc).isoformat()
    for rec in ooc_records:
        others = found_map[rec["q_id"]]
        others.sort(key=lambda x: 0 if x["answers"] == "yes" else 1)
        rec["screening"] = {
            "other_valid_sources": others,
            "screened_at": screened_at,
            "model": args.model,
            "retrieval_config": f"{INGEST_RUN_ID} + hybrid_rrf_bge",
        }
        rec["possible_alt_evidence"] = False
        rec["answer_found_elsewhere"] = len(others) > 0
        rec["quote_support_weak"] = False

    # Append ONLY new records to eval/goldset_draft.jsonl (existing records untouched)
    with DRAFT_PATH.open("a", encoding="utf-8") as f:
        for r in ooc_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    est_cost = (state["in_tok"] / 1_000_000) * in_price + (state["out_tok"] / 1_000_000) * out_price
    meta = {
        "created_at": created_at,
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "proposed": len(raw_qs),
        "filtered_org_in_corpus": len(filtered_out),
        "filtered_examples": filtered_out,
        "added_total": len(ooc_records),
        "added_ru": sum(1 for r in ooc_records if r["language"] == "ru"),
        "added_en": sum(1 for r in ooc_records if r["language"] == "en"),
        "split_dev": sum(1 for r in ooc_records if r["split"] == "dev"),
        "split_test": sum(1 for r in ooc_records if r["split"] == "test"),
        "answer_found_elsewhere_count": sum(1 for r in ooc_records if r["answer_found_elsewhere"]),
        "api_calls": state["calls"],
        "prompt_tokens": state["in_tok"],
        "completion_tokens": state["out_tok"],
        "estimated_cost_usd": round(est_cost, 4),
        "max_cost_usd": args.max_cost_usd,
    }
    (EVAL_DIR / "ooc_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if OOC_CANDS_PATH.exists():
        OOC_CANDS_PATH.unlink()

    print(
        f"[ooc] Done! Appended {len(ooc_records)} out-of-corpus questions to {DRAFT_PATH} "
        f"(answer_found_elsewhere={meta['answer_found_elsewhere_count']}, cost~${est_cost:.4f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
