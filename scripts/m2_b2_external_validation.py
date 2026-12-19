"""Mission 2 Block 2.2: External Validation on unseen Corpus v2 documents (frozen v1 pipeline, ZERO tuning).

1. Runs frozen v1 ingest recipe (pymupdf_text recursive 400/60, t0 and t1) on full active corpus (v1 + v2).
2. Generates >=100 dual-validated questions STRICTLY from new v2_* documents (gpt-6-luna + Ollama qwen2.5:7b)
   -> eval/goldset_external_v2.jsonl.
3. Evaluates 5 frozen v1 retrieval configs (avara_like, center_t0_rrf, t1_rrf, t0_rrf_bge, t1_rrf_bge)
   on the combined v1+v2 index, reporting metrics separately for v1 (test) and v2 (external unseen)!
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator

MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
OUT_DIR = ROOT / "results" / "m2_block2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXT_GOLD_PATH = ROOT / "eval" / "goldset_external_v2.jsonl"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _extract_json(txt: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*\}", (txt or "").strip(), re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _ensure_v2_ingest() -> Tuple[str, str]:
    """Build t0 and t1 ingest runs over all active docs (v1 + v2) using exact frozen v1 params."""
    cfg_dir = ROOT / "configs" / "ingest_v2"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    main_py = ROOT / ".venv" / "Scripts" / "python.exe"
    run_ids = []
    for tag, prepend in (("t0", False), ("t1", True)):
        rid = f"v2_all_pymupdf_text_recursive_400_60_{tag}"
        run_ids.append(rid)
        chunks_p = ROOT / "data" / "chunks" / rid / "chunks.jsonl"
        if chunks_p.exists():
            print(f"[v2-ingest] Reusing existing {rid}")
            continue
        cfg = {
            "run_id": rid,
            "parser": "pymupdf_text",
            "prepend_doc_title": prepend,
            "cleaning": {
                "enabled": True,
                "remove_headers_footers": True,
                "header_footer_zone_ratio": 0.12,
                "header_footer_min_page_ratio": 0.4,
                "clean_pua_and_bullets": True,
                "fix_hyphenation": True,
                "normalize_whitespace": True,
                "unicode_nfkc": True,
                "normalize_mixed_script": False,
            },
            "chunker": {
                "type": "recursive",
                "chunk_size": 400,
                "chunk_overlap": 60,
                "max_tokens_hard": 480,
            },
            "doc_filter": {"status": "active"},
        }
        cp = cfg_dir / f"{rid}.yaml"
        cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"[v2-ingest] Running {rid}...", flush=True)
        subprocess.run([str(main_py), "-m", "rag_lab.ingest.run_ingest", "--config", str(cp)], cwd=str(ROOT), check=True)
    return run_ids[0], run_ids[1]


def main() -> int:
    assert_budget_available(0.60)
    t0_run, t1_run = _ensure_v2_ingest()

    active_docs: Dict[str, Dict[str, Any]] = {}
    v2_doc_ids = set()
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().lower() == "active":
                active_docs[row["doc_id"]] = row
                if row["doc_id"].startswith("v2_"):
                    v2_doc_ids.add(row["doc_id"])
    print(f"[ext-val] Active docs total={len(active_docs)}, new v2 docs={len(v2_doc_ids)}", flush=True)

    # Generate >=100 dual-validated external questions strictly from v2 docs
    if EXT_GOLD_PATH.exists() and len(EXT_GOLD_PATH.read_text(encoding="utf-8").splitlines()) >= 100:
        ext_qs = [json.loads(ln) for ln in EXT_GOLD_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[ext-val] Loaded existing {len(ext_qs)} external v2 questions.")
    else:
        chunks_t1 = [json.loads(ln) for ln in (ROOT / "data" / "chunks" / t1_run / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        v2_chunks_by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for c in chunks_t1:
            if c["doc_id"] not in v2_doc_ids:
                continue
            txt = c.get("text") or ""
            if len(txt) < 350 or len(txt) > 2200 or c.get("page_start") == 1:
                continue
            if "......" in txt or "СОДЕРЖАНИЕ" in txt.upper() or "TABLE OF CONTENTS" in txt.upper():
                continue
            v2_chunks_by_doc.setdefault(c["doc_id"], []).append(c)

        rng = random.Random(202602)
        plan: List[Tuple[Dict[str, Any], str, str]] = []
        qtypes = ["factoid", "factoid", "procedural", "definition", "factoid", "cross_lingual"]
        idx = 0
        # Sample evenly ~7 chunks per v2 doc (~140 candidates)
        for did in sorted(v2_chunks_by_doc.keys()):
            pool = v2_chunks_by_doc[did]
            rng.shuffle(pool)
            doc_lang = (active_docs[did].get("language") or "ru").lower()
            if doc_lang not in ("ru", "en"):
                doc_lang = "ru"
            for c in pool[:8]:
                qt = qtypes[idx % len(qtypes)]
                qlang = ("en" if doc_lang == "ru" else "ru") if qt == "cross_lingual" else doc_lang
                plan.append((c, qt, qlang))
                idx += 1
        plan = plan[:145]
        print(f"[ext-val] Generating {len(plan)} external v2 candidate questions across {len(v2_chunks_by_doc)} new docs...", flush=True)

        gen = OpenAIGenerator(model="gpt-6-luna")
        raw_cands: List[Dict[str, Any]] = []
        gin = gout = gcalls = 0
        gcost = 0.0

        def _gen_one(i: int, c: Dict[str, Any], qt: str, qlang: str) -> Optional[Dict[str, Any]]:
            doc = active_docs[c["doc_id"]]
            lang_lbl = "Russian" if qlang == "ru" else "English"
            sys_p = 'Return strict JSON only: {"question": "...", "short_answer": "...", "evidence_quote": "..."}'
            up = (
                f"Document: {doc['title']}\nOrg: {doc['source_org']}\nType: {qt}\nQuestion language: {lang_lbl}\n"
                f"Excerpt:\n{c['text']}\n\n"
                "Rules: (1) Explicitly name the organization or document; (2) No document codes/dates/headers; "
                "(3) Paraphrase (>3 word copy avoided); (4) short_answer follows strictly from evidence_quote; "
                "(5) evidence_quote MUST be a VERBATIM substring (<=30 words) from the Excerpt."
            )
            g = gen.generate(sys_p, up, max_tokens=260)
            obj = _extract_json(g["answer"])
            if not obj:
                return None
            q, a, ev = (obj.get("question") or "").strip(), (obj.get("short_answer") or "").strip(), (obj.get("evidence_quote") or "").strip()
            if not q or not a or not ev or _norm(ev) not in _norm(c["text"]):
                return None
            return {
                "q_id": f"q_ext_{i:04d}",
                "answerable": True,
                "split": "external_v2",
                "language": qlang,
                "doc_language": doc["language"],
                "question_type": qt,
                "question": q,
                "short_answer": a,
                "evidence": [{"doc_id": c["doc_id"], "quote": ev, "page": c.get("page_start")}],
                "alt_evidence": [],
                "source_org": doc["source_org"],
                "_in": g["input_tokens"], "_out": g["output_tokens"], "_cost": g["cost_usd"],
            }

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_gen_one, i + 1, c, qt, ql) for i, (c, qt, ql) in enumerate(plan)]
            for f in as_completed(futs):
                r = f.result()
                if r:
                    gin += r.pop("_in"); gout += r.pop("_out"); gcost += r.pop("_cost"); gcalls += 1
                    raw_cands.append(r)
        raw_cands.sort(key=lambda x: x["q_id"])
        log_api_cost("M2-B2", "external_v2:generate", "gpt-6-luna", gcalls, gin, gout, gcost, f"Generated {len(raw_cands)} v2 cands")

        # Dual validate (gpt-6-luna + Ollama qwen2.5:7b)
        print(f"[ext-val] Dual-validating {len(raw_cands)} external v2 candidates (gpt-6-luna + qwen2.5:7b)...", flush=True)
        sys_v = 'Strict benchmark validator. Return JSON only: {"verdict": "accept"|"reject"}'
        val1: Dict[str, str] = {}
        vin = vout = vcalls = 0
        vc = 0.0

        def _v1(r: Dict[str, Any]) -> Tuple[str, str, int, int, float]:
            up = f"Q: {r['question']}\nA: {r['short_answer']}\nQuote: {r['evidence'][0]['quote']}\nAccept if self-contained (names org/doc), answer follows strictly from quote, not boilerplate."
            g = gen.generate(sys_v, up, max_tokens=80)
            ver = "accept" if str((_extract_json(g["answer"]) or {}).get("verdict", "")).lower() == "accept" else "reject"
            return r["q_id"], ver, g["input_tokens"], g["output_tokens"], g["cost_usd"]

        with ThreadPoolExecutor(max_workers=8) as ex:
            for qid, ver, i_t, o_t, c_u in ex.map(_v1, raw_cands):
                val1[qid] = ver; vin += i_t; vout += o_t; vc += c_u; vcalls += 1
        log_api_cost("M2-B2", "external_v2:val1", "gpt-6-luna", vcalls, vin, vout, vc, "Validator 1 on v2 cands")

        ol = OllamaGenerator(model="qwen2.5:7b")
        val2: Dict[str, str] = {}
        for i, r in enumerate(raw_cands, start=1):
            up = f"Q: {r['question']}\nA: {r['short_answer']}\nQuote: {r['evidence'][0]['quote']}\nAccept if self-contained (names org/doc), answer follows strictly from quote, not boilerplate."
            g = ol.generate(sys_v, up, max_tokens=80)
            val2[r["q_id"]] = "accept" if str((_extract_json(g["answer"]) or {}).get("verdict", "")).lower() == "accept" else "reject"
            if i % 40 == 0 or i == len(raw_cands):
                print(f"  [ext-val2 qwen2.5:7b] {i}/{len(raw_cands)} done", flush=True)

        ext_qs = []
        for r in raw_cands:
            if val1.get(r["q_id"]) == "accept" and val2.get(r["q_id"]) == "accept":
                r["validation_level"] = "auto_dual"
                r["review_status"] = "pending"
                ext_qs.append(r)

        EXT_GOLD_PATH.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ext_qs) + "\n", encoding="utf-8")
        agree = sum(1 for r in raw_cands if val1.get(r["q_id"]) == val2.get(r["q_id"])) / max(1, len(raw_cands))
        print(f"[ext-val] Dual-accepted {len(ext_qs)}/{len(raw_cands)} external v2 questions (agreement={agree:.1%}).", flush=True)

    # Free Ollama VRAM before launching .venv-retrieval!
    subprocess.run(["ollama", "stop", "qwen2.5:7b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Evaluate FROZEN v1 retrieval configs on combined v1+v2 index for BOTH v1 (test) and v2 (external)!
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    eval_script = f"""
import json, yaml, sys, hashlib
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import bootstrap_ci, compare_runs, holm_bonferroni

v1_test = [json.loads(l) for l in Path(r"{ROOT / 'eval' / 'goldset_silver.jsonl'}").read_text(encoding="utf-8").splitlines() if l.strip()]
v1_test = [q for q in v1_test if q.get("split") == "test" and q.get("answerable", True) and q.get("evidence")]
v2_ext = [json.loads(l) for l in Path(r"{EXT_GOLD_PATH}").read_text(encoding="utf-8").splitlines() if l.strip()]

configs = [
    ("avara_like_t0", "{t0_run}", "configs/retrieval/avara_like.yaml"),
    ("center_t0_rrf", "{t0_run}", "configs/retrieval/hybrid_rrf.yaml"),
    ("t1_rrf", "{t1_run}", "configs/retrieval/hybrid_rrf.yaml"),
    ("t0_rrf_bge", "{t0_run}", "configs/retrieval/hybrid_rrf_bge.yaml"),
    ("t1_rrf_bge_frozen_v1", "{t1_run}", "configs/retrieval/hybrid_rrf_bge.yaml"),
]

def eval_set(eng, cby, qs):
    rows = []
    for q in qs:
        hits, tr = eng.search(q["question"], top_k=10)
        evs = list(q.get("evidence") or []) + list(q.get("alt_evidence") or [])
        first_rank = None
        for h in hits:
            if any(chunk_matches_evidence(cby[h["chunk_id"]], e) for e in evs):
                first_rank = h["rank"]
                break
        r5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
        r10 = 1.0 if (first_rank is not None and first_rank <= 10) else 0.0
        mrr = (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0
        rows.append({{"q_id": str(q["q_id"]).strip(), "answerable": True, "recall@5": r5, "recall@10": r10, "mrr@10": mrr, "lat_ms": tr.get("total_ms", 0.0)}})
    return {{
        "n": len(rows),
        "recall@5": bootstrap_ci([r["recall@5"] for r in rows], seed=42),
        "recall@10": bootstrap_ci([r["recall@10"] for r in rows], seed=42),
        "mrr@10": bootstrap_ci([r["mrr@10"] for r in rows], seed=42),
        "avg_ms": round(sum(r["lat_ms"] for r in rows) / max(1, len(rows)), 1),
        "per_q": rows,
    }}

out = {{"v1_n": len(v1_test), "v2_n": len(v2_ext), "configs": {{}}, "bootstrap_v2": {{}}}}
perq_v2 = {{}}
for name, ing, rcfg_p in configs:
    rcfg_text = Path(r"{ROOT}" + "/" + rcfg_p).read_text(encoding="utf-8")
    cfg_hash = hashlib.sha256((ing + ":" + rcfg_text).encode("utf-8")).hexdigest()[:12]
    rcfg = yaml.safe_load(rcfg_text)
    eng = RetrievalEngine(ing, rcfg)
    cby = {{c["chunk_id"]: c for c in eng.chunks}}
    r_v1 = eval_set(eng, cby, v1_test)
    r_v2 = eval_set(eng, cby, v2_ext)
    perq_v2[name] = r_v2.pop("per_q")
    r_v1.pop("per_q")
    out["configs"][name] = {{"config_hash": cfg_hash, "v1_on_44docs": r_v1, "v2_external": r_v2}}
    print(f"[{{name}}] v1 R@5={{r_v1['recall@5']['mean']:.3f}} MRR={{r_v1['mrr@10']['mean']:.3f}} | v2_ext R@5={{r_v2['recall@5']['mean']:.3f}} MRR={{r_v2['mrr@10']['mean']:.3f}} ({{r_v2['avg_ms']}}ms)", flush=True)

# Paired bootstrap on external v2: title effect, reranker effect, and frozen_v1 vs center & avara_like
cmp_specs = [
    ("title_effect_v2 (t1_rrf vs center_t0_rrf)", "center_t0_rrf", "t1_rrf"),
    ("reranker_effect_v2 (t0_rrf_bge vs center_t0_rrf)", "center_t0_rrf", "t0_rrf_bge"),
    ("frozen_v1_vs_center_v2", "center_t0_rrf", "t1_rrf_bge_frozen_v1"),
    ("frozen_v1_vs_avara_v2", "avara_like_t0", "t1_rrf_bge_frozen_v1"),
]
raw_ps = []
for label, a_k, b_k in cmp_specs:
    res = compare_runs(perq_v2[a_k], perq_v2[b_k], metric="recall@5", n_boot=1000, seed=42)
    out["bootstrap_v2"][label] = res
    raw_ps.append(res["p_value"])
adj_ps = holm_bonferroni(raw_ps)
for (label, _, _), ph in zip(cmp_specs, adj_ps):
    out["bootstrap_v2"][label]["p_holm"] = ph

Path(r"{OUT_DIR / 'external_validation_results.json'}").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
"""
    subprocess.run([str(ret_py), "-c", eval_script], cwd=str(ROOT), check=True)
    print(f"[ext-val] Done -> {OUT_DIR / 'external_validation_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
