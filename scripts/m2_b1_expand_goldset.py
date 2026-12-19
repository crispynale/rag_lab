"""Mission 2 Block 1.2 & 1.3: Expand silver goldset to >=300 accepted (>=80 EN, >=35 in_corpus_hard).

- Preserves ALL 164 items from eval/goldset_silver.jsonl with identical q_id and split.
- Tags existing non-out_of_corpus unanswerables as unanswerable_kind="in_corpus_hard".
- Generates new answerable questions (~165: ~60 EN, ~105 RU) and ~55 in_corpus_hard unanswerable questions
  from unused chunks of the 22 active docs.
- Screens in_corpus_hard candidates against corpus (top-5 BM25 hits checked by gpt-6-luna) to ensure
  the answer is genuinely absent from ALL 22 docs.
- Runs Dual Independent Validation:
    Validator 1: OpenAI gpt-6-luna (temperature=0, JSON)
    Validator 2: Local Ollama qwen2.5:7b (independent model family, blind to Validator 1!)
- Accepts items where BOTH validators return "accept" (deterministic hash split 30% dev / 70% test).
- Writes eval/goldset_silver_v2.jsonl + eval/goldset_silver_v2_meta.json (never modifies v1 or reviewed!).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator
from rag_lab.service.app import LightweightBM25

MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
CHUNKS_PATH = ROOT / "data" / "chunks" / "c22_pymupdf_text_recursive_400_60_t1" / "chunks.jsonl"
SILVER_V1_PATH = ROOT / "eval" / "goldset_silver.jsonl"
SILVER_V2_PATH = ROOT / "eval" / "goldset_silver_v2.jsonl"
OUT_DIR = ROOT / "results" / "m2_block1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _det_split(q_id: str, seed: int = 42, dev_ratio: float = 0.30) -> str:
    h = hashlib.sha256(f"{seed}:{q_id}".encode("utf-8")).hexdigest()
    val = int(h[:8], 16) / 0xFFFFFFFF
    return "dev" if val < dev_ratio else "test"


def _extract_json(txt: str) -> Optional[Dict[str, Any]]:
    txt = (txt or "").strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _load_active_docs() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().lower() == "active":
                out[row["doc_id"]] = row
    return out


def _word_overlap(q: str, quote: str) -> float:
    qw = {w for w in re.findall(r"[0-9A-Za-zА-Яа-яЁё]{4,}", (q or "").lower())}
    ew = {w for w in re.findall(r"[0-9A-Za-zА-Яа-яЁё]{4,}", (quote or "").lower())}
    return len(qw & ew) / max(1, len(qw))


def main() -> int:
    assert_budget_available(0.80)
    rng = random.Random(2026)
    active_docs = _load_active_docs()
    chunks = [json.loads(ln) for ln in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunks = [c for c in chunks if c["doc_id"] in active_docs]
    bm25 = LightweightBM25(chunks)

    v1 = [json.loads(ln) for ln in SILVER_V1_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Normalize v1 unanswerable_kind without touching q_id or split
    v1_clean = []
    existing_quotes = []
    for r in v1:
        r2 = dict(r)
        if not r2.get("answerable", True) and not r2.get("unanswerable_kind"):
            r2["unanswerable_kind"] = "in_corpus_hard"
        v1_clean.append(r2)
        for ev in (r2.get("evidence") or []):
            if ev.get("quote"):
                existing_quotes.append(_norm(ev["quote"])[:60])

    # Filter candidate chunks: skip page 1 boilerplate, short chunks, or chunks already quoted in v1
    cand_by_lang: Dict[str, List[Dict[str, Any]]] = {"ru": [], "en": []}
    for c in chunks:
        txt = c.get("text") or ""
        if len(txt) < 350 or len(txt) > 2200:
            continue
        if c.get("page_start") == 1:
            continue
        if "......" in txt or "СОДЕРЖАНИЕ" in txt.upper() or "TABLE OF CONTENTS" in txt.upper():
            continue
        nt = _norm(txt)
        if any(qsub and qsub in nt for qsub in existing_quotes):
            continue
        lang = (active_docs[c["doc_id"]].get("language") or "ru").strip().lower()
        if lang not in ("ru", "en"):
            lang = "ru"
        cand_by_lang[lang].append(c)

    rng.shuffle(cand_by_lang["ru"])
    rng.shuffle(cand_by_lang["en"])

    # Pick 65 EN + 110 RU chunks for new answerable Qs, plus 55 chunks (35 RU + 20 EN) for in_corpus_hard unanswerables
    ans_plan: List[Tuple[Dict[str, Any], str, str]] = []
    qtypes_cycle = ["factoid", "factoid", "procedural", "factoid", "definition", "cross_lingual"]
    for i, c in enumerate(cand_by_lang["en"][:65]):
        qt = qtypes_cycle[i % len(qtypes_cycle)]
        qlang = "ru" if qt == "cross_lingual" else "en"
        ans_plan.append((c, qt, qlang))
    for i, c in enumerate(cand_by_lang["ru"][:110]):
        qt = qtypes_cycle[i % len(qtypes_cycle)]
        qlang = "en" if qt == "cross_lingual" else "ru"
        ans_plan.append((c, qt, qlang))

    unans_plan: List[Tuple[Dict[str, Any], str]] = []
    for c in cand_by_lang["ru"][110:145]:
        unans_plan.append((c, "ru"))
    for c in cand_by_lang["en"][65:85]:
        unans_plan.append((c, "en"))

    gen = OpenAIGenerator(model="gpt-6-luna")
    gen_in = gen_out = 0
    gen_cost = 0.0
    gen_calls = 0

    cand_cache = OUT_DIR / "expanded_candidates_raw.jsonl"
    if cand_cache.exists():
        raw_cands = [json.loads(ln) for ln in cand_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[expand] Loaded {len(raw_cands)} cached raw candidates.")
    else:
        print(f"[expand] Generating {len(ans_plan)} answerable + {len(unans_plan)} in_corpus_hard candidates...", flush=True)
        raw_cands: List[Dict[str, Any]] = []

        def _gen_ans(idx: int, c: Dict[str, Any], qt: str, qlang: str) -> Optional[Dict[str, Any]]:
            doc = active_docs[c["doc_id"]]
            lang_label = "Russian" if qlang == "ru" else "English"
            sys_p = (
                "You create high-quality corporate RAG benchmark questions. Return strict JSON only: "
                '{"question": "...", "short_answer": "...", "evidence_quote": "..."}'
            )
            user_p = (
                f"Document title: {doc['title']}\nOrganization: {doc['source_org']}\n"
                f"Question type: {qt}\nQuestion language: {lang_label}\n"
                f"Passage:\n{c['text']}\n\n"
                "Rules:\n"
                "1. Question MUST explicitly name the organization or document so it is self-contained across a multi-org corpus.\n"
                "2. Do NOT ask about document codes, edition numbers, approval dates, or headers.\n"
                "3. Paraphrase the question (avoid copying >3 consecutive words from the passage).\n"
                "4. short_answer must follow strictly and completely from evidence_quote alone.\n"
                "5. evidence_quote MUST be a VERBATIM substring (<=30 words) copied exactly from the Passage above."
            )
            g = gen.generate(sys_p, user_p, max_tokens=260)
            obj = _extract_json(g["answer"])
            if not obj:
                return None
            q = (obj.get("question") or "").strip()
            a = (obj.get("short_answer") or "").strip()
            ev = (obj.get("evidence_quote") or "").strip()
            if not q or not a or not ev:
                return None
            if _norm(ev) not in _norm(c["text"]):
                return None
            if _word_overlap(q, ev) > 0.65:
                return None
            return {
                "q_id": f"q_m2_{idx:04d}",
                "answerable": True,
                "language": qlang,
                "doc_language": doc["language"],
                "question_type": qt,
                "question": q,
                "short_answer": a,
                "evidence": [{
                    "doc_id": c["doc_id"],
                    "quote": ev,
                    "page": c.get("page_start"),
                    "section_index": c.get("section_index"),
                }],
                "alt_evidence": [],
                "passage_text": c["text"],
                "source_org": doc["source_org"],
                "doc_title": doc["title"],
                "_in": g["input_tokens"], "_out": g["output_tokens"], "_cost": g["cost_usd"],
            }

        def _gen_unans(idx: int, c: Dict[str, Any], qlang: str) -> Optional[Dict[str, Any]]:
            doc = active_docs[c["doc_id"]]
            lang_label = "Russian" if qlang == "ru" else "English"
            sys_p = (
                "You create HARD in-corpus unanswerable questions for a corporate RAG benchmark. Return strict JSON only: "
                '{"question": "...", "why_unanswerable": "..."}'
            )
            user_p = (
                f"Document title: {doc['title']}\nOrganization: {doc['source_org']}\n"
                f"Question language: {lang_label}\n"
                f"Passage:\n{c['text']}\n\n"
                "Task: Write ONE highly plausible, specific question about the SAME organization and topic "
                "(e.g. a specific numeric fee, exact fine amount in tenge/USD, specific room/office number, "
                "specific software vendor name, or specific sub-committee quorum rule) whose answer is NOT stated in this passage "
                "and is very unlikely to be stated anywhere in this policy document. Name the organization explicitly."
            )
            g = gen.generate(sys_p, user_p, max_tokens=220)
            obj = _extract_json(g["answer"])
            if not obj or not (obj.get("question") or "").strip():
                return None
            return {
                "q_id": f"q_m2_u{idx:04d}",
                "answerable": False,
                "unanswerable_kind": "in_corpus_hard",
                "language": qlang,
                "doc_language": doc["language"],
                "question_type": "unanswerable",
                "question": obj["question"].strip(),
                "short_answer": "",
                "evidence": [],
                "alt_evidence": [],
                "target_doc_id": c["doc_id"],
                "passage_text": c["text"],
                "source_org": doc["source_org"],
                "doc_title": doc["title"],
                "_in": g["input_tokens"], "_out": g["output_tokens"], "_cost": g["cost_usd"],
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_gen_ans, i + 1, c, qt, ql) for i, (c, qt, ql) in enumerate(ans_plan)]
            futs += [ex.submit(_gen_unans, i + 1, c, ql) for i, (c, ql) in enumerate(unans_plan)]
            for f in as_completed(futs):
                res = f.result()
                if res:
                    gen_in += res.pop("_in", 0)
                    gen_out += res.pop("_out", 0)
                    gen_cost += res.pop("_cost", 0.0)
                    gen_calls += 1
                    raw_cands.append(res)

        raw_cands.sort(key=lambda x: x["q_id"])
        cand_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in raw_cands) + "\n", encoding="utf-8")
        log_api_cost("M2-B1", "expand_goldset:generate", "gpt-6-luna", gen_calls, gen_in, gen_out, gen_cost, f"Generated {len(raw_cands)} candidates")
        print(f"[expand] Generated {len(raw_cands)} valid raw candidates (cost=${gen_cost:.4f}).", flush=True)

    # Step 2: Screen in_corpus_hard unanswerables against top-5 BM25 hits across ALL 22 docs!
    screen_cache = OUT_DIR / "expanded_screened.jsonl"
    if screen_cache.exists():
        screened = [json.loads(ln) for ln in screen_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        unans_cands = [r for r in raw_cands if not r["answerable"]]
        ans_cands = [r for r in raw_cands if r["answerable"]]
        print(f"[expand] Screening {len(unans_cands)} in_corpus_hard unanswerables against full 22-doc corpus...", flush=True)
        sc_in = sc_out = sc_calls = 0
        sc_cost = 0.0
        kept_unans = []

        def _screen_one(r: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, int, int, float]:
            hits = bm25.search(r["question"], top_k=5)
            ctx = "\n\n".join(f"[{h['doc_id']}]: {h['text'][:500]}" for h in hits)
            sys_p = 'Check if ANY excerpt answers the question. Return JSON only: {"answered": true|false}'
            g = gen.generate(sys_p, f"Question: {r['question']}\n\nExcerpts:\n{ctx}", max_tokens=80)
            obj = _extract_json(g["answer"]) or {}
            is_clean_unans = not bool(obj.get("answered", False))
            return r, is_clean_unans, g["input_tokens"], g["output_tokens"], g["cost_usd"]

        with ThreadPoolExecutor(max_workers=8) as ex:
            for r, ok, tin, tout, tc in ex.map(_screen_one, unans_cands):
                sc_in += tin; sc_out += tout; sc_cost += tc; sc_calls += 1
                if ok:
                    kept_unans.append(r)

        log_api_cost("M2-B1", "expand_goldset:screen_unans", "gpt-6-luna", sc_calls, sc_in, sc_out, sc_cost, f"Kept {len(kept_unans)}/{len(unans_cands)} clean in_corpus_hard")
        screened = ans_cands + kept_unans
        screen_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in screened) + "\n", encoding="utf-8")
        print(f"[expand] Kept {len(kept_unans)}/{len(unans_cands)} clean in_corpus_hard unanswerables.", flush=True)

    # Step 3: Dual Independent Validation (Validator 1 = gpt-6-luna, Validator 2 = local Ollama qwen2.5:7b)
    v1_cache = OUT_DIR / "expanded_val1_gpt6.json"
    v2_cache = OUT_DIR / "expanded_val2_qwen.json"

    def _val_prompt(r: Dict[str, Any]) -> Tuple[str, str]:
        sys_p = 'Strict RAG benchmark validator. Return JSON only: {"verdict": "accept"|"reject", "reason": "<short>"}'
        if r["answerable"]:
            ev = r["evidence"][0]["quote"]
            up = (
                f"Question: {r['question']}\nShort answer: {r['short_answer']}\nEvidence quote: {ev}\n"
                "Accept ONLY if: (1) question is self-contained (names org/doc), (2) answer follows strictly from the quote, "
                "(3) not about document codes/headers/edition numbers."
            )
        else:
            up = (
                f"Unanswerable question (in_corpus_hard): {r['question']}\nTarget org: {r.get('source_org')}\n"
                "Accept ONLY if: question is realistic, specific, names the organization, and genuinely asks for a detail "
                "unlikely to be answered in a general policy document."
            )
        return sys_p, up

    if v1_cache.exists():
        val1 = json.loads(v1_cache.read_text(encoding="utf-8"))
    else:
        print(f"[expand] Running Validator 1 (gpt-6-luna) on {len(screened)} candidates...", flush=True)
        val1 = {}
        vin = vout = vcalls = 0
        vc = 0.0

        def _v1(r: Dict[str, Any]) -> Tuple[str, str, int, int, float]:
            sp, up = _val_prompt(r)
            g = gen.generate(sp, up, max_tokens=100)
            obj = _extract_json(g["answer"]) or {}
            ver = "accept" if str(obj.get("verdict", "")).lower() == "accept" else "reject"
            return r["q_id"], ver, g["input_tokens"], g["output_tokens"], g["cost_usd"]

        with ThreadPoolExecutor(max_workers=8) as ex:
            for qid, ver, tin, tout, tc in ex.map(_v1, screened):
                val1[qid] = ver
                vin += tin; vout += tout; vc += tc; vcalls += 1
        v1_cache.write_text(json.dumps(val1, indent=2), encoding="utf-8")
        log_api_cost("M2-B1", "expand_goldset:val1", "gpt-6-luna", vcalls, vin, vout, vc, "Validator 1 on new candidates")

    if v2_cache.exists():
        val2 = json.loads(v2_cache.read_text(encoding="utf-8"))
    else:
        print(f"[expand] Running independent Validator 2 (Ollama qwen2.5:7b) on {len(screened)} candidates...", flush=True)
        ol = OllamaGenerator(model="qwen2.5:7b")
        val2 = {}
        for idx, r in enumerate(screened, start=1):
            sp, up = _val_prompt(r)
            g = ol.generate(sp, up, max_tokens=100)
            obj = _extract_json(g["answer"]) or {}
            val2[r["q_id"]] = "accept" if str(obj.get("verdict", "")).lower() == "accept" else "reject"
            if idx % 40 == 0 or idx == len(screened):
                print(f"  [val2 qwen2.5:7b] {idx}/{len(screened)} done", flush=True)
        v2_cache.write_text(json.dumps(val2, indent=2), encoding="utf-8")

    # Compute inter-validator agreement on new candidates
    both_acc = sum(1 for r in screened if val1.get(r["q_id"]) == "accept" and val2.get(r["q_id"]) == "accept")
    agree = sum(1 for r in screened if val1.get(r["q_id"]) == val2.get(r["q_id"]))
    raw_agree = agree / max(1, len(screened))

    new_accepted = []
    for r in screened:
        if val1.get(r["q_id"]) == "accept" and val2.get(r["q_id"]) == "accept":
            rec = {k: v for k, v in r.items() if k != "passage_text"}
            rec["split"] = _det_split(rec["q_id"])
            rec["validation_level"] = "auto_dual"
            rec["review_status"] = "pending"
            rec["validator1"] = "gpt-6-luna"
            rec["validator2"] = "qwen2.5:7b"
            new_accepted.append(rec)

    combined = v1_clean + new_accepted
    SILVER_V2_PATH.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n", encoding="utf-8")
    sha = hashlib.sha256(SILVER_V2_PATH.read_bytes()).hexdigest()

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sha256": sha,
        "v1_count": len(v1_clean),
        "new_candidates_screened": len(screened),
        "new_dual_accepted": len(new_accepted),
        "new_inter_validator_agreement": round(raw_agree, 4),
        "total_count": len(combined),
        "by_split": dict(Counter(r["split"] for r in combined)),
        "by_lang": dict(Counter(r["language"] for r in combined)),
        "by_type": dict(Counter(r["question_type"] for r in combined)),
        "by_unans_kind": dict(Counter(r.get("unanswerable_kind") for r in combined if not r.get("answerable", True))),
    }
    (ROOT / "eval" / "goldset_silver_v2_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[expand] DONE:", json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
