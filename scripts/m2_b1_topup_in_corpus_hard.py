"""Top-up in_corpus_hard unanswerables to >=35 total (and >=30 newly added) + evaluate abstention on them."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator
from rag_lab.generation.prompts import PROMPT_VARIANTS, build_context_block
from rag_lab.service.app import LightweightBM25

SILVER_V2_PATH = ROOT / "eval" / "goldset_silver_v2.jsonl"
CHUNKS_PATH = ROOT / "data" / "chunks" / "c22_pymupdf_text_recursive_400_60_t1" / "chunks.jsonl"
MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
OUT_DIR = ROOT / "results" / "m2_block1"


def _extract_json(txt: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", (txt or "").strip(), re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _det_split(q_id: str, seed: int = 42, dev_ratio: float = 0.30) -> str:
    h = hashlib.sha256(f"{seed}:{q_id}".encode("utf-8")).hexdigest()
    return "dev" if (int(h[:8], 16) / 0xFFFFFFFF) < dev_ratio else "test"


def _is_abstain(ans: str) -> bool:
    low = (ans or "").lower()
    return any(
        m in low
        for m in (
            "нет ответа", "не содержат ответа", "не указано", "отсутствует", "не найдено",
            "не предоставлено", "нет информации", "do not contain", "does not contain",
            "not stated", "not mentioned", "no information", "cannot be answered", "not specified",
        )
    )


def main() -> int:
    assert_budget_available(0.25)
    active_docs = {}
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().lower() == "active":
                active_docs[row["doc_id"]] = row
    chunks = [json.loads(ln) for ln in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    chunks = [c for c in chunks if c["doc_id"] in active_docs]
    bm25 = LightweightBM25(chunks)

    v2 = [json.loads(ln) for ln in SILVER_V2_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cur_hard = [r for r in v2 if not r.get("answerable", True) and r.get("unanswerable_kind") == "in_corpus_hard"]
    print(f"[topup] Current in_corpus_hard={len(cur_hard)}")

    gen = OpenAIGenerator(model="gpt-6-luna")
    ol = OllamaGenerator(model="qwen2.5:7b")

    if len(cur_hard) < 38:
        rng = random.Random(777)
        pool = [c for c in chunks if 350 <= len(c.get("text") or "") <= 1800 and c.get("page_start") != 1]
        rng.shuffle(pool)
        need_cands = 28
        cands = []
        tin = tout = calls = 0
        cost = 0.0

        def _make_hard(idx: int, c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            doc = active_docs[c["doc_id"]]
            qlang = doc["language"] if doc["language"] in ("ru", "en") else "ru"
            lang_lbl = "Russian" if qlang == "ru" else "English"
            g = gen.generate(
                'Create a HARD in-corpus unanswerable question. Return JSON only: {"question": "..."}',
                f"Org: {doc['source_org']}\nDoc: {doc['title']}\nLang: {lang_lbl}\nExcerpt:\n{c['text'][:1000]}\n"
                "Ask a realistic, specific question naming the organization about an exact monetary fine, exact room/building address, "
                "specific software tool name, or exact internal phone extension NOT mentioned anywhere in the policy.",
                max_tokens=160,
            )
            obj = _extract_json(g["answer"]) or {}
            q = (obj.get("question") or "").strip()
            if not q:
                return None
            # Screen against top-5 BM25
            hits = bm25.search(q, top_k=5)
            ctx = "\n\n".join(f"[{h['doc_id']}]: {h['text'][:400]}" for h in hits)
            g2 = gen.generate('Return JSON only: {"answered": true|false}', f"Q: {q}\n\n{ctx}", max_tokens=60)
            if (_extract_json(g2["answer"]) or {}).get("answered", False):
                return None
            return {
                "q_id": f"q_m2_uh{idx:04d}",
                "answerable": False,
                "unanswerable_kind": "in_corpus_hard",
                "language": qlang,
                "doc_language": doc["language"],
                "question_type": "unanswerable",
                "question": q,
                "short_answer": "",
                "evidence": [],
                "alt_evidence": [],
                "target_doc_id": c["doc_id"],
                "source_org": doc["source_org"],
                "doc_title": doc["title"],
                "_in": g["input_tokens"] + g2["input_tokens"],
                "_out": g["output_tokens"] + g2["output_tokens"],
                "_cost": g["cost_usd"] + g2["cost_usd"],
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_make_hard, i + 1, pool[i]) for i in range(need_cands)]
            for f in futs:
                r = f.result()
                if r:
                    tin += r.pop("_in"); tout += r.pop("_out"); cost += r.pop("_cost"); calls += 2
                    cands.append(r)
        if calls:
            log_api_cost("M2-B1", "topup_in_corpus_hard:gen+screen", "gpt-6-luna", calls, tin, tout, cost, f"Topup {len(cands)} cands")

        # Dual validate (gpt-6-luna + qwen2.5:7b)
        added = []
        v_in = v_out = v_calls = 0
        v_cost = 0.0
        sys_v = 'Return JSON only: {"verdict": "accept"|"reject"}'
        for r in cands:
            up = f"Unanswerable question (in_corpus_hard): {r['question']}\nOrg: {r['source_org']}\nAccept if realistic, names org, and asks for a specific detail unlikely to be in a general policy."
            g1 = gen.generate(sys_v, up, max_tokens=60)
            v_in += g1["input_tokens"]; v_out += g1["output_tokens"]; v_cost += g1["cost_usd"]; v_calls += 1
            if str((_extract_json(g1["answer"]) or {}).get("verdict", "")).lower() != "accept":
                continue
            g2 = ol.generate(sys_v, up, max_tokens=60)
            if str((_extract_json(g2["answer"]) or {}).get("verdict", "")).lower() != "accept":
                continue
            r["split"] = _det_split(r["q_id"])
            r["validation_level"] = "auto_dual"
            r["review_status"] = "pending"
            r["validator1"] = "gpt-6-luna"
            r["validator2"] = "qwen2.5:7b"
            added.append(r)
        if v_calls:
            log_api_cost("M2-B1", "topup_in_corpus_hard:val1", "gpt-6-luna", v_calls, v_in, v_out, v_cost, f"Accepted {len(added)}")

        v2.extend(added)
        SILVER_V2_PATH.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in v2) + "\n", encoding="utf-8")
        sha = hashlib.sha256(SILVER_V2_PATH.read_bytes()).hexdigest()
        meta_p = ROOT / "eval" / "goldset_silver_v2_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        meta["sha256"] = sha
        meta["total_count"] = len(v2)
        meta["by_split"] = dict(Counter(r["split"] for r in v2))
        meta["by_lang"] = dict(Counter(r["language"] for r in v2))
        meta["by_type"] = dict(Counter(r["question_type"] for r in v2))
        meta["by_unans_kind"] = dict(Counter(r.get("unanswerable_kind") for r in v2 if not r.get("answerable", True)))
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[topup] Added {len(added)} in_corpus_hard -> total={len(v2)}, by_unans_kind={meta['by_unans_kind']}", flush=True)

    # Evaluate Hybrid (gpt-6-luna) & Local (qwen2.5:7b) on ALL test unanswerables in silver_v2 (out_of_corpus vs in_corpus_hard)
    test_unans = [r for r in v2 if r["split"] == "test" and not r.get("answerable", True)]
    print(f"[unans-eval] Evaluating {len(test_unans)} test unanswerables (gpt-6-luna & qwen2.5:7b)...", flush=True)
    res_by_gen: Dict[str, Dict[str, Any]] = {}
    tin = tout = calls = 0
    cost = 0.0
    for gname, gobj in (("hybrid_gpt6luna", gen), ("local_qwen2_5_7b", ol)):
        counts = {"out_of_corpus": [0, 0], "in_corpus_hard": [0, 0]}
        for r in test_unans:
            kind = r.get("unanswerable_kind") or "in_corpus_hard"
            hits = bm25.search(r["question"], top_k=5)
            cby = {h["chunk_id"]: h for h in hits}
            ctx, _ = build_context_block(hits, cby, k=5)
            g = gobj.generate(PROMPT_VARIANTS["gen_v1"], f"{ctx}\n\nQuestion: {r['question']}", max_tokens=160)
            if g["cost_usd"] > 0:
                tin += g["input_tokens"]; tout += g["output_tokens"]; cost += g["cost_usd"]; calls += 1
            counts[kind][1] += 1
            if _is_abstain(g["answer"]):
                counts[kind][0] += 1
        res_by_gen[gname] = {
            k: {"abstained": v[0], "n": v[1], "abstention_recall": round(v[0] / max(1, v[1]), 4)}
            for k, v in counts.items()
        }
    if calls:
        log_api_cost("M2-B1", "unans_kind_eval:hybrid", "gpt-6-luna", calls, tin, tout, cost, "Abstention by unanswerable_kind on v2 test")
    (OUT_DIR / "unans_kind_v2_eval.json").write_text(json.dumps(res_by_gen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[unans-eval] RESULTS:", json.dumps(res_by_gen, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
