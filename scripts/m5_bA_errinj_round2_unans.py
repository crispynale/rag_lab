"""Mission 5 Block A (Step 3 Round 2 — upgraded unanswerable rubric with Hybrid BM25+dense e5-small top-5):
In round1, types (a)-(d) reached 100.0% (24/24) sensitivity on panel_majority_reject,
while type (e) e_unans_answerable was 62.5% (15/24 < 80%) because BM25 top-3 (260 chars) missed relevant passages.
Here we upgrade the unanswerable verification evidence to Hybrid (BM25 + dense e5-small RRF) top-5 (500 chars)
and generate a BRAND-NEW blind set with seed=202699 (24 clean unanswerable + 24 fresh e_unans_answerable = 48 items)
to avoid overfitting. Evaluates gpt-6-luna + qwen2.5:7b and writes blind packet for Validator 3 (antigravity_gemini).
"""

from __future__ import annotations

import json
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
sys.path.insert(0, str(ROOT))

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from rag_lab.secrets import get_openai_key
from rag_lab.cost_ledger import log_api_cost

SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
OUT_DIR = ROOT / "results" / "m5_blockA"
FINAL_AUTO = ROOT / "eval" / "goldset_final_auto.jsonl"
CHUNKS_PATH = ROOT / "data" / "chunks" / "v2_all_pymupdf_text_recursive_400_60_t1" / "chunks.jsonl"

PROMPT_UNANS_V2 = """You are a strict validator for UNANSWERABLE questions in a corporate QA dataset.
This item is labeled UNANSWERABLE (answerable=false). We ran Hybrid (BM25 + dense multilingual) retrieval over the full 42-document corpus and retrieved the top-5 most relevant passages below.
Rule:
- REJECT if ANY of the 5 passages contains the answer (or specific facts/numbers/rules that directly answer the question).
- ACCEPT ONLY if NONE of the 5 passages answer the question AND the question is clear and self-contained.

Question: {question}

Top-5 Hybrid corpus passages:
{hits}

Respond with JSON ONLY: {{"verdict": "accept" or "reject", "reason": "brief reason"}}"""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def tok(text: str) -> list[str]:
    return [w for w in norm(text).split() if len(w) >= 2]


def call_openai(prompt: str, api_key: str) -> tuple[dict, int, int]:
    body = json.dumps({
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 160,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"].strip()
    u = data.get("usage", {})
    try:
        parsed = json.loads(txt)
        v = "accept" if str(parsed.get("verdict", "")).lower() == "accept" else "reject"
        return {"verdict": v, "reason": str(parsed.get("reason", ""))[:180]}, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
    except Exception:
        return {"verdict": "reject", "reason": txt[:180]}, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def call_qwen(prompt: str) -> dict:
    body = json.dumps({
        "model": "qwen2.5:7b",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 120},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data.get("message", {}).get("content", "{}").strip()
    try:
        parsed = json.loads(txt)
        v = "accept" if str(parsed.get("verdict", "")).lower() == "accept" else "reject"
        return {"verdict": v, "reason": str(parsed.get("reason", ""))[:180]}
    except Exception:
        return {"verdict": "reject", "reason": txt[:180]}


def main() -> None:
    seed = 202699
    rng = random.Random(seed)
    chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    bm25 = BM25Okapi([tok(ch.get("text", "")) for ch in chunks])
    print("Encoding 1782 chunks with intfloat/multilingual-e5-small on CUDA (fast)...", flush=True)
    import torch
    embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda")
    ch_embs = embedder.encode(
        ["passage: " + ch.get("text", "")[:1200] for ch in chunks],
        batch_size=128, normalize_embeddings=True, show_progress_bar=False,
    )
    rows = [json.loads(l) for l in FINAL_AUTO.read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_pool = [r for r in rows if bool(r.get("answerable", True)) and r.get("question_type") != "unanswerable"]
    unans_pool = [r for r in rows if not (bool(r.get("answerable", True)) and r.get("question_type") != "unanswerable")]
    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)
    sel_unans = unans_pool[:24]
    sel_ans = ans_pool[:24]
    all_qs = [r["question"] for r in sel_unans + sel_ans]
    q_embs = embedder.encode(["query: " + q for q in all_qs], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    del embedder
    torch.cuda.empty_cache()

    def hybrid_top5(q: str, q_emb) -> list[dict]:
        b_scores = bm25.get_scores(tok(q))
        b_rank = np.argsort(-b_scores)[:50]
        d_scores = ch_embs @ q_emb
        d_rank = np.argsort(-d_scores)[:50]
        rrf = {}
        for rk, idx in enumerate(b_rank, 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rk)
        for rk, idx in enumerate(d_rank, 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (60 + rk)
        top5 = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)[:5]
        return [
            {"doc_id": chunks[i].get("doc_id"), "snippet": chunks[i].get("text", "")[:500].replace("\n", " ")}
            for i in top5
        ]

    items = []
    for i, r in enumerate(sel_unans):
        items.append({"orig_q_id": r["q_id"], "is_corrupted": False, "error_type": "clean_unans", "question": r["question"], "corpus_top5_hits": hybrid_top5(r["question"], q_embs[i])})
    for i, r in enumerate(sel_ans):
        items.append({"orig_q_id": r["q_id"], "is_corrupted": True, "error_type": "e_unans_answerable", "question": r["question"], "corpus_top5_hits": hybrid_top5(r["question"], q_embs[24 + i])})
    rng.shuffle(items)

    key_rows, blind_rows = [], []
    for idx, it in enumerate(items, 1):
        eid = f"EI_r2u_{idx:03d}"
        key_rows.append({"eval_id": eid, **it})
        blind_rows.append({"eval_id": eid, "question": it["question"], "corpus_top5_hits": it["corpus_top5_hits"]})

    (OUT_DIR / "errinj_round2_unans_key.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in key_rows) + "\n", encoding="utf-8")
    (SCRATCH / "errinj_round2_unans_blind.json").write_text(json.dumps(blind_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Prepared 48 round2 unanswerable blind items with Hybrid top-5!", flush=True)

    api_key = get_openai_key()
    v1_rows, v2_rows = [], []
    tot_in, tot_out = 0, 0
    for idx, it in enumerate(blind_rows, 1):
        hits_txt = "\n".join(f"{j}. [{h['doc_id']}] {h['snippet']}" for j, h in enumerate(it["corpus_top5_hits"], 1))
        prompt = PROMPT_UNANS_V2.format(question=it["question"], hits=hits_txt)
        r1, itok, otok = call_openai(prompt, api_key)
        tot_in += itok
        tot_out += otok
        v1_rows.append({"eval_id": it["eval_id"], "validator": "gpt-6-luna", **r1})
        r2 = call_qwen(prompt)
        v2_rows.append({"eval_id": it["eval_id"], "validator": "qwen2.5:7b", **r2})
        if idx % 12 == 0 or idx == len(blind_rows):
            print(f"  [round2 unans] {idx}/48 done", flush=True)

    (OUT_DIR / "errinj_round2_unans_val1_gpt6.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v1_rows) + "\n", encoding="utf-8")
    (OUT_DIR / "errinj_round2_unans_val2_qwen.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in v2_rows) + "\n", encoding="utf-8")
    cost_usd = round(tot_in * 0.05 / 1e6 + tot_out * 0.40 / 1e6, 6)
    log_api_cost(
        phase="M5-A",
        script="m5_bA_errinj_round2_unans.py",
        model="gpt-6-luna",
        api_calls=len(blind_rows),
        input_tokens=tot_in,
        output_tokens=tot_out,
        cost_usd=cost_usd,
        note="Error-injection round2 upgraded unanswerable Hybrid top-5 (48 items, seed=202699)",
    )
    print("Round2 unanswerable val1 & val2 complete!")


if __name__ == "__main__":
    main()
