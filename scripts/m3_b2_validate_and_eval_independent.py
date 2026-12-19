"""Mission 3 Block 2 (Part 2): Dual blind validation (gpt-6-luna + qwen2.5:7b) and frozen retrieval eval
on 115 independent Gemini-authored questions across all 20 v2 documents.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.generation.generators import OllamaGenerator, OpenAIGenerator
from scripts.m3_b2_difficulty_and_sample import analyze_dataset_features

CAND_PATH = ROOT / "eval" / "goldset_external_v2_independent_candidates.jsonl"
OUT_GOLD = ROOT / "eval" / "goldset_external_v2_independent.jsonl"
OUT_DIR = ROOT / "results" / "m3_block2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _extract_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _cohen_kappa(v1: list[str], v2: list[str]) -> float:
    n = len(v1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(v1, v2) if a == b) / n
    cats = set(v1) | set(v2)
    pe = sum((v1.count(c) / n) * (v2.count(c) / n) for c in cats)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def run_dual_validation(cands: list[dict]) -> tuple[list[dict], dict]:
    val1_path = OUT_DIR / "ind_val1_gpt6.json"
    val2_path = OUT_DIR / "ind_val2_qwen.json"

    sys_v = (
        "You are a strict QA benchmark validator. Output ONLY valid JSON: "
        '{"verdict": "accept" or "reject", "reason": "short"}. '
        "Accept if the question is self-contained (names the organization/document), "
        "non-boilerplate, and the short_answer follows strictly from the quote."
    )

    if val1_path.exists():
        val1 = json.loads(val1_path.read_text(encoding="utf-8"))
        print(f"[ind-val1] Loaded cached gpt-6-luna verdicts ({len(val1)})", flush=True)
    else:
        assert_budget_available(0.05)
        gen = OpenAIGenerator(model="gpt-6-luna")
        val1 = {}
        in_tok = out_tok = 0
        cost = 0.0
        for i, r in enumerate(cands, 1):
            up = f"Q: {r['question']}\nA: {r['short_answer']}\nQuote: {r['evidence'][0]['quote']}"
            g = gen.generate(sys_v, up, max_tokens=80)
            in_tok += int(g.get("input_tokens", 0))
            out_tok += int(g.get("output_tokens", 0))
            cost += float(g.get("cost_usd", 0.0))
            parsed = _extract_json(g.get("answer", "")) or {}
            val1[r["q_id"]] = "accept" if str(parsed.get("verdict", "")).lower() == "accept" else "reject"
            if i % 30 == 0 or i == len(cands):
                print(f"  [ind-val1 gpt-6-luna] {i}/{len(cands)} done (cost=${cost:.4f})", flush=True)
        log_api_cost(
            phase="M3-B2",
            script="m3_b2_validate_and_eval_independent.py",
            model="gpt-6-luna",
            api_calls=len(cands),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            note="Validator 1 (gpt-6-luna) on 115 Gemini-authored v2 external questions",
        )
        val1_path.write_text(json.dumps(val1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if val2_path.exists():
        val2 = json.loads(val2_path.read_text(encoding="utf-8"))
        print(f"[ind-val2] Loaded cached qwen2.5:7b verdicts ({len(val2)})", flush=True)
    else:
        ol = OllamaGenerator(model="qwen2.5:7b")
        val2 = {}
        for i, r in enumerate(cands, 1):
            up = f"Q: {r['question']}\nA: {r['short_answer']}\nQuote: {r['evidence'][0]['quote']}"
            g = ol.generate(sys_v, up, max_tokens=80)
            parsed = _extract_json(g.get("answer", "")) or {}
            val2[r["q_id"]] = "accept" if str(parsed.get("verdict", "")).lower() == "accept" else "reject"
            if i % 30 == 0 or i == len(cands):
                print(f"  [ind-val2 qwen2.5:7b] {i}/{len(cands)} done", flush=True)
        val2_path.write_text(json.dumps(val2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        subprocess.run(["ollama", "stop", "qwen2.5:7b"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    v1_list = [val1[r["q_id"]] for r in cands]
    v2_list = [val2[r["q_id"]] for r in cands]
    agree = sum(1 for a, b in zip(v1_list, v2_list) if a == b) / max(1, len(cands))
    kappa = _cohen_kappa(v1_list, v2_list)

    accepted = []
    for r in cands:
        if val1.get(r["q_id"]) == "accept" and val2.get(r["q_id"]) == "accept":
            item = dict(r)
            item["validation_level"] = "auto_dual_independent"
            item["validators"] = ["gpt-6-luna", "qwen2.5:7b"]
            item["review_status"] = "pending"
            accepted.append(item)

    OUT_GOLD.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in accepted) + "\n", encoding="utf-8")
    stats = {
        "n_candidates": len(cands),
        "val1_gpt6_accept": sum(1 for x in v1_list if x == "accept"),
        "val2_qwen_accept": sum(1 for x in v2_list if x == "accept"),
        "dual_accepted": len(accepted),
        "agreement": round(agree, 4),
        "cohen_kappa": kappa,
    }
    print(f"[ind-val] {json.dumps(stats)}", flush=True)
    return accepted, stats


def eval_frozen_on_independent(accepted_path: Path) -> dict:
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    out_json = OUT_DIR / "independent_retrieval_eval.json"
    code = f"""
import hashlib, json, sys, yaml
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import bootstrap_ci, clopper_pearson_ci, compare_runs, holm_bonferroni

qs = [json.loads(l) for l in Path(r"{accepted_path}").read_text(encoding="utf-8").splitlines() if l.strip()]
t0 = "v2_all_pymupdf_text_recursive_400_60_t0"
t1 = "v2_all_pymupdf_text_recursive_400_60_t1"

configs = [
    ("bm25_t1", t1, "configs/retrieval/bm25_stem.yaml"),
    ("dense_e5_t1", t1, "configs/retrieval/dense_e5s.yaml"),
    ("avara_like_t0", t0, "configs/retrieval/avara_like.yaml"),
    ("center_t0_rrf", t0, "configs/retrieval/hybrid_rrf.yaml"),
    ("t1_rrf", t1, "configs/retrieval/hybrid_rrf.yaml"),
    ("t0_rrf_bge", t0, "configs/retrieval/hybrid_rrf_bge.yaml"),
    ("t1_rrf_bge_frozen_v1", t1, "configs/retrieval/hybrid_rrf_bge.yaml"),
]

perq = {{}}
out = {{"n": len(qs), "configs": {{}}, "bootstrap_r5": {{}}, "bootstrap_mrr": {{}}}}
for name, ing, rcfg_p in configs:
    rcfg_text = (Path(r"{ROOT}") / rcfg_p).read_text(encoding="utf-8")
    cfg_hash = hashlib.sha256((ing + ":" + rcfg_text).encode("utf-8")).hexdigest()[:12]
    rcfg = yaml.safe_load(rcfg_text)
    eng = RetrievalEngine(ing, rcfg)
    cby = {{c["chunk_id"]: c for c in eng.chunks}}
    rows = []
    for q in qs:
        hits, tr = eng.search(q["question"], top_k=10)
        evs = list(q.get("evidence") or []) + list(q.get("alt_evidence") or [])
        fr = None
        for h in hits:
            if any(chunk_matches_evidence(cby[h["chunk_id"]], e) for e in evs):
                fr = h["rank"]
                break
        rows.append({{
            "q_id": str(q["q_id"]).strip(),
            "answerable": True,
            "recall@5": 1.0 if (fr is not None and fr <= 5) else 0.0,
            "recall@10": 1.0 if (fr is not None and fr <= 10) else 0.0,
            "mrr@10": (1.0 / fr) if (fr is not None and fr <= 10) else 0.0,
            "lat_ms": tr.get("total_ms", 0.0),
        }})
    perq[name] = rows
    k5 = sum(1 for r in rows if r["recall@5"] >= 0.5)
    k10 = sum(1 for r in rows if r["recall@10"] >= 0.5)
    out["configs"][name] = {{
        "config_hash": cfg_hash,
        "recall@5": clopper_pearson_ci(k5, len(rows)),
        "recall@10": clopper_pearson_ci(k10, len(rows)),
        "mrr@10": bootstrap_ci([r["mrr@10"] for r in rows], seed=42),
        "avg_ms": round(sum(r["lat_ms"] for r in rows) / max(1, len(rows)), 1),
    }}
    print(f"[ind {{name}}] R@5={{out['configs'][name]['recall@5']['mean']:.4f}} [{{out['configs'][name]['recall@5']['ci_low']:.4f}},{{out['configs'][name]['recall@5']['ci_high']:.4f}}] | MRR={{out['configs'][name]['mrr@10']['mean']:.4f}}", flush=True)

cmp_specs = [
    ("title_effect_ind (t1_rrf vs center_t0_rrf)", "center_t0_rrf", "t1_rrf"),
    ("reranker_effect_ind (t0_rrf_bge vs center_t0_rrf)", "center_t0_rrf", "t0_rrf_bge"),
    ("frozen_v1_vs_center_ind", "center_t0_rrf", "t1_rrf_bge_frozen_v1"),
    ("frozen_v1_vs_avara_ind", "avara_like_t0", "t1_rrf_bge_frozen_v1"),
]
for m, key in [("recall@5", "bootstrap_r5"), ("mrr@10", "bootstrap_mrr")]:
    ps = []
    for label, a_k, b_k in cmp_specs:
        res = compare_runs(perq[a_k], perq[b_k], metric=m, n_boot=2000, seed=42)
        out[key][label] = res
        ps.append(res["p_value"])
    for (label, _, _), ph in zip(cmp_specs, holm_bonferroni(ps)):
        out[key][label]["p_holm"] = ph

Path(r"{out_json}").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
"""
    subprocess.run([str(ret_py), "-c", code], cwd=str(ROOT), check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    cands = [json.loads(l) for l in CAND_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[m3-b2] Loaded {len(cands)} independent Gemini candidates.", flush=True)
    accepted, val_stats = run_dual_validation(cands)
    eval_res = eval_frozen_on_independent(OUT_GOLD)

    manifest_by_id = {}
    with (ROOT / "corpus" / "manifest.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            manifest_by_id[row["doc_id"]] = row
    ind_features = analyze_dataset_features(accepted, manifest_by_id)

    full = {
        "validation_stats": val_stats,
        "independent_features": ind_features,
        "retrieval_eval": eval_res,
    }
    (OUT_DIR / "independent_external_validation.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[m3-b2] Done -> results/m3_block2/independent_external_validation.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
