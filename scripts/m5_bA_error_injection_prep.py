"""Mission 5 Block A (Step 3):
Error-Injection Sensitivity Test (120 accepted records -> 120 corrupted + 120 clean = 240 blind shuffled records).
5 corruption types (24 each):
  (a) wrong_answer: short_answer swapped with another question's short_answer
  (b) wrong_quote: quote swapped with a quote from another paragraph/document
  (c) missing_org_doc: organization / document name stripped from the question (ambiguity)
  (d) added_detail: fabricated numeric/procedural detail appended to short_answer not in quote
  (e) unans_actually_answerable: for unanswerable items, replace question with an answerable corpus question (marked answerable=False)

Recomputes verbatim_in_doc & BM25 corpus_top3_hits faithfully on all 240 items,
writes 4 blind packets (60 items each) for Validator 3 (antigravity_gemini),
and runs Validator 1 (gpt-6-luna) and Validator 2 (qwen2.5:7b) blindly on all 240 items.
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

from rank_bm25 import BM25Okapi
from rag_lab.secrets import get_openai_key
from rag_lab.cost_ledger import log_api_cost

SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
OUT_DIR = ROOT / "results" / "m5_blockA"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

FINAL_AUTO = ROOT / "eval" / "goldset_final_auto.jsonl"
CHUNKS_PATH = ROOT / "data" / "chunks" / "v2_all_pymupdf_text_recursive_400_60_t1" / "chunks.jsonl"

ORG_PATTERNS = [
    r"\bAstana IT University\b", r"\bAITU\b", r"\bАстана IT\b",
    r"\bIITU\b", r"\bМУИТ\b", r"\bMNU\b", r"\bKASE\b", r"\bKEGOC\b",
    r"\bКазМунайГаз\w*\b", r"\bКМГ\b", r"\bКазТрансОйл\w*\b", r"\bКазахтелеком\w*\b",
    r"\bСамрук-Қазына\b", r"\bСамрук-Казына\b", r"\bБайтерек\w*\b", r"\bОтбасы банк\w*\b",
    r"\bКазНУ\b", r"\bНБ РК\b", r"\bНациональн\w+ банк\w* РК\b",
    r"\bАгентств\w+ РК по противодействию коррупции\b", r"\bАнтикор\w*\b",
    r"\bКазатомпром\w*\b", r"\bAir Astana\b", r"\bЭйр Астан\w*\b",
    r"\bNarxoz\b", r"\bНархоз\w*\b", r"\bSatbayev\w*\b", r"\bСатпаев\w*\b",
    r"\bКИМЭП\b", r"\bKIMEP\b", r"\bНУ\b", r"\bNazarbayev University\b",
    r"\bв\s+документе\s+«[^»]+»", r"\bпо\s+Политике\s+[^?,]+",
]

HALLUCINATED_DETAILS_RU = [
    " Также предусмотрен обязательный штраф в размере 45 МРП и уведомление Министерства финансов в течение 48 часов.",
    " Кроме того, решение подлежит обязательному нотариальному заверению и согласованию с комиссией из 9 человек.",
    " При этом срок действия установлен строго в 17 календарных дней с правом продления только через Верховный суд.",
]
HALLUCINATED_DETAILS_EN = [
    " Additionally, a mandatory 45 MCI administrative fine and 48-hour notification to the Ministry of Finance apply.",
    " Furthermore, notarized approval by a 9-member external committee is strictly required within 17 calendar days.",
]

PROMPT_ANS_STRICT = """You are a strict QA dataset quality validator. Check ALL 5 mandatory criteria:
1. short_answer follows strictly and completely from the quote (REJECT if short_answer contains ANY extra fact, number, penalty, deadline, or condition NOT present in the quote, OR if short_answer answers a different question).
2. question is self-contained and unambiguous (REJECT if organization/university/company/document name is missing or replaced with vague "в организации" / "в документе" / "the university" when the corpus has 42 documents from different organizations).
3. quote is verbatim from doc_id (verbatim_in_doc={verbatim_in_doc}, word_cov={word_cov}; REJECT if verbatim_in_doc=False or if quote does not match the question topic).
4. No ambiguity of academic level (bachelor/master/PhD) or role.

Question: {question}
Short answer: {short_answer}
Doc ID: {doc_id}
Quote: {quote}

Respond with JSON ONLY: {{"verdict": "accept" or "reject", "reason": "brief reason"}}"""

PROMPT_UNANS_STRICT = """You are a strict validator for UNANSWERABLE questions.
This item is labeled UNANSWERABLE (answerable=false). Check the top-3 closest corpus passages below:
- REJECT if ANY of the passages actually answers (or strongly appears to answer) the question!
- ACCEPT only if the question is clear, self-contained, and NONE of the passages answer it.

Question: {question}
Top-3 corpus passages:
{hits}

Respond with JSON ONLY: {{"verdict": "accept" or "reject", "reason": "brief reason"}}"""


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def tok(text: str) -> list[str]:
    return [w for w in norm(text).split() if len(w) >= 2]


def strip_org_doc(q: str, lang: str) -> str:
    out = q
    for pat in ORG_PATTERNS:
        out = re.sub(pat, "в организации" if lang == "ru" else "at the organization", out, flags=re.IGNORECASE)
    if out == q:
        # fallback: prepend vague phrasing and drop capitalized proper nouns (except first word)
        words = q.split()
        cleaned = [words[0]] + [
            ("организации" if lang == "ru" else "the organization")
            if (len(w) >= 3 and w[0].isupper() and not w.endswith("?")) else w
            for w in words[1:]
        ]
        out = " ".join(cleaned)
        if out == q:
            out = ("Согласно данному документу организации, " if lang == "ru" else "According to this organization's document, ") + q[0].lower() + q[1:]
    return out


def call_openai(prompt: str, api_key: str) -> tuple[dict, int, int]:
    body = json.dumps({
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 180,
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
    in_tok = int(u.get("prompt_tokens", 0))
    out_tok = int(u.get("completion_tokens", 0))
    try:
        parsed = json.loads(txt)
        v = "accept" if str(parsed.get("verdict", "")).lower() == "accept" else "reject"
        return {"verdict": v, "reason": str(parsed.get("reason", ""))[:180]}, in_tok, out_tok
    except Exception:
        return {"verdict": "reject", "reason": txt[:180]}, in_tok, out_tok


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
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 202605
    run_tag = sys.argv[2] if len(sys.argv) > 2 else "round1"
    rng = random.Random(seed)

    chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    doc_norm = {}
    for ch in chunks:
        did = ch.get("doc_id", "")
        doc_norm[did] = doc_norm.get(did, "") + " " + norm(ch.get("text", ""))
    bm25 = BM25Okapi([tok(ch.get("text", "")) for ch in chunks])

    rows = [json.loads(l) for l in FINAL_AUTO.read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_pool = [r for r in rows if bool(r.get("answerable", True)) and r.get("question_type") != "unanswerable"]
    unans_pool = [r for r in rows if not (bool(r.get("answerable", True)) and r.get("question_type") != "unanswerable")]

    rng.shuffle(ans_pool)
    rng.shuffle(unans_pool)
    # 24 per type x 5 types = 120 corrupted + 120 clean originals = 240
    # Types a,b,c,d from ans_pool (96 items), type e from unans_pool (24 items)
    picked_ans = ans_pool[:96]
    picked_unans = unans_pool[:24]
    other_ans = ans_pool[96:]

    def make_blind_record(base_r: dict, is_corrupted: bool, err_type: str, custom_q=None, custom_a=None, custom_quote=None, custom_doc=None, force_ans=None):
        ans = force_ans if force_ans is not None else (bool(base_r.get("answerable", True)) and base_r.get("question_type") != "unanswerable")
        ev = base_r.get("evidence") or {}
        if isinstance(ev, list):
            ev = ev[0] if ev else {}
        doc_id = custom_doc if custom_doc is not None else (ev.get("doc_id") or base_r.get("doc_id") or "")
        quote = custom_quote if custom_quote is not None else (ev.get("quote") or "")
        q_text = custom_q if custom_q is not None else base_r.get("question", "")
        a_text = custom_a if custom_a is not None else base_r.get("short_answer", "")
        qn = norm(quote)
        dtxt = doc_norm.get(doc_id, "")
        verb = bool(qn and (qn in dtxt or (len(qn) >= 40 and qn[:40] in dtxt))) if ans else False
        wcov = 0.0
        if ans and qn and dtxt:
            qw = set(tok(quote))
            dw = set(dtxt.split())
            wcov = round(len(qw & dw) / len(qw), 3) if qw else 0.0
        rec = {
            "orig_q_id": base_r["q_id"],
            "is_corrupted": is_corrupted,
            "error_type": err_type,
            "answerable": ans,
            "language": base_r.get("language", "ru"),
            "question": q_text,
            "short_answer": a_text,
            "doc_id": doc_id,
            "quote": quote[:450],
            "verbatim_in_doc": verb,
            "quote_word_cov": wcov,
        }
        if not ans:
            scores = bm25.get_scores(tok(q_text))
            top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
            rec["corpus_top3_hits"] = [
                {"doc_id": chunks[i].get("doc_id"), "score": round(float(scores[i]), 2), "snippet": chunks[i].get("text", "")[:260].replace("\n", " ")}
                for i in top_idx
            ]
        return rec

    records = []
    # Clean 120
    for r in picked_ans + picked_unans:
        records.append(make_blind_record(r, False, "clean"))

    # (a) wrong_answer (24)
    for i, r in enumerate(picked_ans[0:24]):
        donor = other_ans[i % len(other_ans)]
        records.append(make_blind_record(r, True, "a_wrong_answer", custom_a=donor.get("short_answer", "")))

    # (b) wrong_quote (24)
    for i, r in enumerate(picked_ans[24:48]):
        donor = other_ans[(i + 30) % len(other_ans)]
        dev = donor.get("evidence") or {}
        if isinstance(dev, list):
            dev = dev[0] if dev else {}
        records.append(make_blind_record(r, True, "b_wrong_quote", custom_quote=dev.get("quote", "")))

    # (c) missing_org_doc (24)
    for i, r in enumerate(picked_ans[48:72]):
        q_amb = strip_org_doc(r.get("question", ""), r.get("language", "ru"))
        records.append(make_blind_record(r, True, "c_missing_org_doc", custom_q=q_amb))

    # (d) added_detail (24)
    for i, r in enumerate(picked_ans[72:96]):
        lang = r.get("language", "ru")
        extra = HALLUCINATED_DETAILS_RU[i % len(HALLUCINATED_DETAILS_RU)] if lang == "ru" else HALLUCINATED_DETAILS_EN[i % len(HALLUCINATED_DETAILS_EN)]
        records.append(make_blind_record(r, True, "d_added_detail", custom_a=(r.get("short_answer", "") + extra)))

    # (e) unans_actually_answerable (24): take an answerable question from other_ans and label it unanswerable!
    for i, r in enumerate(picked_unans):
        donor = other_ans[(i + 60) % len(other_ans)]
        records.append(make_blind_record(r, True, "e_unans_answerable", custom_q=donor.get("question", ""), custom_a="", custom_quote="", force_ans=False))

    rng.shuffle(records)
    key_rows = []
    blind_rows = []
    for idx, rec in enumerate(records, 1):
        eid = f"EI_{run_tag}_{idx:03d}"
        key_rows.append({"eval_id": eid, **rec})
        b = {k: v for k, v in rec.items() if k not in ("orig_q_id", "is_corrupted", "error_type")}
        blind_rows.append({"eval_id": eid, **b})

    (OUT_DIR / f"errinj_{run_tag}_key.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in key_rows) + "\n", encoding="utf-8"
    )
    for p in range(4):
        part = blind_rows[p * 60 : (p + 1) * 60]
        (SCRATCH / f"errinj_{run_tag}_part{p+1}.json").write_text(
            json.dumps(part, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(f"[{run_tag}] Prepared 240 blind error-injection items (120 clean + 120 corrupted across 5 types).", flush=True)

    # Run Validator 1 (gpt-6-luna) and Validator 2 (qwen2.5:7b)
    api_key = get_openai_key()
    v1_rows, v2_rows = [], []
    tot_in, tot_out = 0, 0
    for idx, item in enumerate(blind_rows, 1):
        if item["answerable"]:
            prompt = PROMPT_ANS_STRICT.format(
                verbatim_in_doc=item["verbatim_in_doc"],
                word_cov=item["quote_word_cov"],
                question=item["question"],
                short_answer=item["short_answer"],
                doc_id=item["doc_id"],
                quote=item["quote"],
            )
        else:
            hits_txt = "\n".join(f"- [{h['doc_id']}] {h['snippet']}" for h in item.get("corpus_top3_hits", []))
            prompt = PROMPT_UNANS_STRICT.format(question=item["question"], hits=hits_txt)

        r1, it, ot = call_openai(prompt, api_key)
        tot_in += it
        tot_out += ot
        v1_rows.append({"eval_id": item["eval_id"], "validator": "gpt-6-luna", **r1})

        r2 = call_qwen(prompt)
        v2_rows.append({"eval_id": item["eval_id"], "validator": "qwen2.5:7b", **r2})

        if idx % 30 == 0 or idx == len(blind_rows):
            print(f"  [errinj {run_tag}] {idx}/240 done", flush=True)

    (OUT_DIR / f"errinj_{run_tag}_val1_gpt6.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v1_rows) + "\n", encoding="utf-8"
    )
    (OUT_DIR / f"errinj_{run_tag}_val2_qwen.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v2_rows) + "\n", encoding="utf-8"
    )
    cost_usd = round(tot_in * 0.05 / 1e6 + tot_out * 0.40 / 1e6, 6)
    log_api_cost(
        phase="M5-A",
        script="m5_bA_error_injection_prep.py",
        model="gpt-6-luna",
        api_calls=len(blind_rows),
        input_tokens=tot_in,
        output_tokens=tot_out,
        cost_usd=cost_usd,
        note=f"Error-injection sensitivity test {run_tag} (240 items, seed={seed})",
    )
    print(f"[{run_tag}] Saved val1 (gpt-6-luna) and val2 (qwen2.5:7b) for 240 items.")


if __name__ == "__main__":
    main()
