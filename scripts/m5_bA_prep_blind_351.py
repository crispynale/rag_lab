"""Mission 5 Block A (Step 1 prep):
Build 100% blind review packets for all 351 records in eval/goldset_silver_v2.jsonl
(stripping all validator1/validator2 fields), enriched ONLY with:
  - programmatic verbatim quote check against the 42-doc active corpus chunks
  - BM25 top-3 corpus passages for unanswerable items (so Validator 3 can verify corpus absence)
Saves 4 compact JSON files under scratch/m5_bA_blind_part{1..4}.json for independent Validator 3 (Gemini) review.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
SILVER_V2 = ROOT / "eval" / "goldset_silver_v2.jsonl"
CHUNKS_PATH = ROOT / "data" / "chunks" / "v2_all_pymupdf_text_recursive_400_60_t1" / "chunks.jsonl"
OUT_DIR = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def tok(text: str) -> list[str]:
    return [w for w in norm(text).split() if len(w) >= 2]


def main() -> None:
    chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    doc_texts: dict[str, str] = {}
    doc_norm_texts: dict[str, str] = {}
    for ch in chunks:
        did = ch.get("doc_id", "")
        txt = ch.get("text", "")
        doc_texts[did] = doc_texts.get(did, "") + "\n" + txt
    for did, txt in doc_texts.items():
        doc_norm_texts[did] = norm(txt)

    corpus_tokens = [tok(ch.get("text", "")) for ch in chunks]
    bm25 = BM25Okapi(corpus_tokens)

    rows = [json.loads(l) for l in SILVER_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    blind_items = []
    for r in rows:
        ans = bool(r.get("answerable", True)) and r.get("question_type") != "unanswerable"
        ev = r.get("evidence") or {}
        if isinstance(ev, list):
            ev = ev[0] if ev else {}
        doc_id = ev.get("doc_id") or r.get("doc_id") or ""
        quote = ev.get("quote") or ""
        quote_n = norm(quote)
        verbatim_exact = False
        quote_word_cov = 0.0
        if ans and quote_n:
            dtxt = doc_norm_texts.get(doc_id, "")
            if quote_n in dtxt:
                verbatim_exact = True
                quote_word_cov = 1.0
            else:
                # check word coverage in doc or across all docs
                qwords = set(tok(quote))
                if qwords and dtxt:
                    dwords = set(dtxt.split())
                    quote_word_cov = round(len(qwords & dwords) / len(qwords), 3)
                # also check substring of first 60 chars
                if len(quote_n) >= 40 and quote_n[:40] in dtxt:
                    verbatim_exact = True

        item = {
            "q_id": r["q_id"],
            "split": r.get("split"),
            "answerable": ans,
            "question_type": r.get("question_type"),
            "language": r.get("language"),
            "question": r.get("question", ""),
            "short_answer": r.get("short_answer", ""),
            "doc_id": doc_id,
            "quote": quote[:500],
            "verbatim_in_doc": verbatim_exact,
            "quote_word_cov": quote_word_cov,
        }
        if not ans:
            q_toks = tok(r.get("question", ""))
            scores = bm25.get_scores(q_toks)
            top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
            item["corpus_top3_hits"] = [
                {
                    "doc_id": chunks[i].get("doc_id"),
                    "score": round(float(scores[i]), 2),
                    "snippet": chunks[i].get("text", "")[:260].replace("\n", " "),
                }
                for i in top_idx
            ]
        blind_items.append(item)

    # Save 4 parts
    n = len(blind_items)
    part_size = (n + 3) // 4
    for p in range(4):
        chunk = blind_items[p * part_size : (p + 1) * part_size]
        out_p = OUT_DIR / f"m5_bA_blind_part{p+1}.json"
        out_p.write_text(json.dumps(chunk, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Wrote {out_p.name}: {len(chunk)} items")
    (OUT_DIR / "m5_bA_blind_all.json").write_text(
        json.dumps(blind_items, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    ans_items = [x for x in blind_items if x["answerable"]]
    print(f"Summary: total={n}, ans={len(ans_items)}, verbatim_in_doc={sum(x['verbatim_in_doc'] for x in ans_items)}/{len(ans_items)}")


if __name__ == "__main__":
    main()
