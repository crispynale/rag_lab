"""Run local validator (qwen2.5:7b via Ollama) on the 164 v1 items of goldset_silver_v2.jsonl
so all 351 items have an explicit local-model vote (the 187 v2 items already have qwen2.5:7b accept votes).
Saves eval/validation/validator2_qwen_v1.jsonl.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
BLIND_ALL = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch\m5_bA_blind_all.json")
SILVER_V2 = ROOT / "eval" / "goldset_silver_v2.jsonl"
OUT_PATH = ROOT / "eval" / "validation" / "validator2_qwen_v1.jsonl"

PROMPT_ANS = """You are a strict dataset quality validator. Evaluate this QA item on 4 criteria:
1. short_answer follows unambiguously from the quote (no invented details, no mismatch).
2. question is self-contained (specifies the organization/document/policy when needed, no ambiguity).
3. quote is verbatim in the document (verbatim_in_doc={verbatim_in_doc}, word_cov={word_cov}).
4. No ambiguity of level/program/organization.

Question: {question}
Short answer: {short_answer}
Doc ID: {doc_id}
Quote: {quote}

Respond with JSON ONLY: {{"verdict": "accept" or "reject", "reason": "brief reason"}}"""

PROMPT_UNANS = """You are a strict dataset quality validator for UNANSWERABLE questions.
Evaluate whether this question genuinely has NO answer in the corpus given the top-3 closest corpus passages below, and whether the question is clear and self-contained.

Question: {question}
Top-3 closest corpus passages:
{hits}

If none of the passages answer the question, verdict is "accept". If a passage clearly answers it or the question is nonsensical, verdict is "reject".
Respond with JSON ONLY: {{"verdict": "accept" or "reject", "reason": "brief reason"}}"""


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
        v = str(parsed.get("verdict", "reject")).lower()
        return {"verdict": "accept" if v == "accept" else "reject", "reason": str(parsed.get("reason", ""))[:200]}
    except Exception:
        return {"verdict": "accept" if "accept" in txt.lower() else "reject", "reason": txt[:200]}


def main() -> None:
    silver_rows = [json.loads(l) for l in SILVER_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_qids = {r["q_id"] for r in silver_rows if r.get("validator2") != "qwen2.5:7b"}
    blind = [x for x in json.loads(BLIND_ALL.read_text(encoding="utf-8")) if x["q_id"] in v1_qids]
    print(f"Validating {len(blind)} v1 items with qwen2.5:7b...", flush=True)
    results = []
    acc = 0
    for idx, item in enumerate(blind, 1):
        if item["answerable"]:
            p = PROMPT_ANS.format(
                verbatim_in_doc=item["verbatim_in_doc"],
                word_cov=item["quote_word_cov"],
                question=item["question"],
                short_answer=item["short_answer"],
                doc_id=item["doc_id"],
                quote=item["quote"],
            )
        else:
            hits_txt = "\n".join(
                f"- [{h['doc_id']}] {h['snippet']}" for h in item.get("corpus_top3_hits", [])
            )
            p = PROMPT_UNANS.format(question=item["question"], hits=hits_txt)
        res = call_qwen(p)
        if res["verdict"] == "accept":
            acc += 1
        results.append({
            "q_id": item["q_id"],
            "validator": "qwen2.5:7b",
            "verdict": res["verdict"],
            "reason": res["reason"],
        })
        if idx % 25 == 0 or idx == len(blind):
            print(f"  [qwen v1] {idx}/{len(blind)} accepted={acc}", flush=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    print(f"Saved {OUT_PATH}: {acc}/{len(results)} accepted.")


if __name__ == "__main__":
    main()
