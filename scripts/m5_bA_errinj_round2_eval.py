"""Evaluate already-generated 48 round2 unanswerable blind items (Hybrid top-5, seed=202699)
in a clean process (zero CUDA memory held) using gpt-6-luna + qwen2.5:7b,
then combine with Validator 3 (antigravity_gemini_v3) once ready and compute exact Clopper-Pearson 95% CIs.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\Univesrity based\Self_Study\Programming\Antigravity\rag_lab")
sys.path.insert(0, str(ROOT))
from rag_lab.secrets import get_openai_key
from rag_lab.cost_ledger import log_api_cost
from rag_lab.eval.metrics import clopper_pearson_ci as cp

SCRATCH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\4c953adf-0975-4341-9749-b5baef24c288\scratch")
OUT_DIR = ROOT / "results" / "m5_blockA"

PROMPT_UNANS_V2 = """You are a strict validator for UNANSWERABLE questions in a corporate QA dataset.
This item is labeled UNANSWERABLE (answerable=false). We ran Hybrid (BM25 + dense multilingual) retrieval over the full 42-document corpus and retrieved the top-5 most relevant passages below.
Rule:
- REJECT if ANY of the 5 passages contains the answer (or specific facts/numbers/rules that directly answer the question).
- ACCEPT ONLY if NONE of the 5 passages answer the question AND the question is clear and self-contained.

Question: {question}

Top-5 Hybrid corpus passages:
{hits}

Respond with JSON ONLY: {{"verdict": "accept" or "reject", "reason": "brief reason"}}"""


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
        "options": {"temperature": 0.0, "num_predict": 100},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data.get("message", {}).get("content", "{}").strip()
    try:
        parsed = json.loads(txt)
        v = "accept" if str(parsed.get("verdict", "")).lower() == "accept" else "reject"
        return {"verdict": v, "reason": str(parsed.get("reason", ""))[:180]}
    except Exception:
        return {"verdict": "reject", "reason": txt[:180]}


def main() -> None:
    blind_rows = json.loads((SCRATCH / "errinj_round2_unans_blind.json").read_text(encoding="utf-8"))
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
        script="m5_bA_errinj_round2_eval.py",
        model="gpt-6-luna",
        api_calls=len(blind_rows),
        input_tokens=tot_in,
        output_tokens=tot_out,
        cost_usd=cost_usd,
        note="Error-injection round2 upgraded unanswerable Hybrid top-5 (48 items, seed=202699)",
    )

    # Score if val3 is ready
    val3_p = SCRATCH / "errinj_round2_unans_val3.jsonl"
    if val3_p.exists():
        keys = [json.loads(l) for l in (OUT_DIR / "errinj_round2_unans_key.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        v1 = {r["eval_id"]: r["verdict"] for r in v1_rows}
        v2 = {r["eval_id"]: r["verdict"] for r in v2_rows}
        v3 = {r["eval_id"]: r["verdict"] for r in (json.loads(l) for l in val3_p.read_text(encoding="utf-8").splitlines() if l.strip())}
        (OUT_DIR / "errinj_round2_unans_val3_gemini.jsonl").write_text(val3_p.read_text(encoding="utf-8"), encoding="utf-8")
        ev = {
            "val1_gpt6": lambda e: v1[e] == "reject",
            "val2_qwen": lambda e: v2[e] == "reject",
            "val3_gemini": lambda e: v3[e] == "reject",
            "panel_majority_reject": lambda e: sum(x == "reject" for x in (v1[e], v2[e], v3[e])) >= 2,
            "panel_any_reject": lambda e: sum(x == "reject" for x in (v1[e], v2[e], v3[e])) >= 1,
        }
        out = {}
        clean = [k for k in keys if not k["is_corrupted"]]
        corr = [k for k in keys if k["is_corrupted"]]
        for name, fn in ev.items():
            s = cp(sum(fn(k["eval_id"]) for k in corr), len(corr))
            f = cp(sum(fn(k["eval_id"]) for k in clean), len(clean))
            out[name] = {"e_unans_sensitivity": s, "clean_unans_frr": f}
            print(f"{name:24s} | e_sens={s['k']}/{s['n']} ({s['mean']*100:5.1f}% [{s['ci_low']*100:4.1f},{s['ci_high']*100:4.1f}]) | clean_FRR={f['k']}/{f['n']} ({f['mean']*100:5.1f}%)")
        (OUT_DIR / "errinj_round2_unans_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
