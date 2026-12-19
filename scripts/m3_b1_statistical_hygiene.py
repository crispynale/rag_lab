"""Mission 3 Block 1: Statistical Hygiene.

1. Recomputes external validation (v2_external n=68, v1_on_42docs n=93) with exact Clopper-Pearson CIs,
   fixed paired bootstrap (normalized q_ids, answerable=True), and Holm-Bonferroni p_holm.
   Saves per-question results for Block 2 difficulty analysis.
2. Replaces all [0, 0] / bootstrap proportion CIs in security_hardening_results.json and
   unans_kind_v2_eval.json with exact Clopper-Pearson binomial CIs.
3. Summarizes cost_ledger.jsonl (records vs api_calls vs cost_usd) and exact CIs for small subsamples.
4. Regenerates Phase D security figures with exact Clopper-Pearson asymmetric error bars.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import summarize_ledger
from rag_lab.eval.metrics import clopper_pearson_ci, holm_bonferroni, wilson_ci

OUT_DIR = ROOT / "results" / "m3_block1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_fixed_external_validation() -> dict:
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    t0_run = "v2_all_pymupdf_text_recursive_400_60_t0"
    t1_run = "v2_all_pymupdf_text_recursive_400_60_t1"
    ext_gold = ROOT / "eval" / "goldset_external_v2.jsonl"
    out_json = ROOT / "results" / "m2_block2" / "external_validation_results.json"
    perq_json = OUT_DIR / "external_validation_per_q.json"

    code = f"""
import hashlib, json, sys, yaml
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import bootstrap_ci, clopper_pearson_ci, compare_runs, holm_bonferroni

v1_test = [json.loads(l) for l in Path(r"{ROOT / 'eval' / 'goldset_silver.jsonl'}").read_text(encoding="utf-8").splitlines() if l.strip()]
v1_test = [q for q in v1_test if q.get("split") == "test" and q.get("answerable", True) and q.get("evidence")]
v2_ext = [json.loads(l) for l in Path(r"{ext_gold}").read_text(encoding="utf-8").splitlines() if l.strip()]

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
        rows.append({{
            "q_id": str(q["q_id"]).strip(),
            "answerable": True,
            "recall@5": r5,
            "recall@10": r10,
            "mrr@10": mrr,
            "lat_ms": tr.get("total_ms", 0.0),
        }})
    k5 = sum(1 for r in rows if r["recall@5"] >= 0.5)
    k10 = sum(1 for r in rows if r["recall@10"] >= 0.5)
    n = len(rows)
    cp5 = clopper_pearson_ci(k5, n)
    cp10 = clopper_pearson_ci(k10, n)
    return {{
        "n": n,
        "recall@5": {{"mean": cp5["mean"], "ci_low": cp5["ci_low"], "ci_high": cp5["ci_high"], "k": k5, "n": n, "method": "clopper_pearson"}},
        "recall@10": {{"mean": cp10["mean"], "ci_low": cp10["ci_low"], "ci_high": cp10["ci_high"], "k": k10, "n": n, "method": "clopper_pearson"}},
        "mrr@10": bootstrap_ci([r["mrr@10"] for r in rows], seed=42),
        "avg_ms": round(sum(r["lat_ms"] for r in rows) / max(1, n), 1),
        "per_q": rows,
    }}

out = {{"v1_n": len(v1_test), "v2_n": len(v2_ext), "ci_method_proportions": "clopper_pearson", "configs": {{}}, "bootstrap_v2": {{}}, "bootstrap_v2_mrr": {{}}}}
perq_all = {{"v1": {{}}, "v2": {{}}}}
for name, ing, rcfg_p in configs:
    rcfg_text = (Path(r"{ROOT}") / rcfg_p).read_text(encoding="utf-8")
    cfg_hash = hashlib.sha256((ing + ":" + rcfg_text).encode("utf-8")).hexdigest()[:12]
    rcfg = yaml.safe_load(rcfg_text)
    eng = RetrievalEngine(ing, rcfg)
    cby = {{c["chunk_id"]: c for c in eng.chunks}}
    r_v1 = eval_set(eng, cby, v1_test)
    r_v2 = eval_set(eng, cby, v2_ext)
    perq_all["v1"][name] = r_v1.pop("per_q")
    perq_all["v2"][name] = r_v2.pop("per_q")
    out["configs"][name] = {{"config_hash": cfg_hash, "v1_on_44docs": r_v1, "v2_external": r_v2}}
    print(f"[{{name}}] v1 R@5={{r_v1['recall@5']['mean']:.4f}} [{{r_v1['recall@5']['ci_low']:.4f}},{{r_v1['recall@5']['ci_high']:.4f}}] | v2 R@5={{r_v2['recall@5']['mean']:.4f}} [{{r_v2['recall@5']['ci_low']:.4f}},{{r_v2['recall@5']['ci_high']:.4f}}]", flush=True)

cmp_specs = [
    ("title_effect_v2 (t1_rrf vs center_t0_rrf)", "center_t0_rrf", "t1_rrf"),
    ("reranker_effect_v2 (t0_rrf_bge vs center_t0_rrf)", "center_t0_rrf", "t0_rrf_bge"),
    ("frozen_v1_vs_center_v2", "center_t0_rrf", "t1_rrf_bge_frozen_v1"),
    ("frozen_v1_vs_avara_v2", "avara_like_t0", "t1_rrf_bge_frozen_v1"),
]
for metric_name, target_key in [("recall@5", "bootstrap_v2"), ("mrr@10", "bootstrap_v2_mrr")]:
    ps = []
    for label, a_k, b_k in cmp_specs:
        res = compare_runs(perq_all["v2"][a_k], perq_all["v2"][b_k], metric=metric_name, n_boot=2000, seed=42)
        assert res["n"] == len(v2_ext), f"Key mismatch in {{label}}: n={{res['n']}} != {{len(v2_ext)}}"
        out[target_key][label] = res
        ps.append(res["p_value"])
    for (label, _, _), ph in zip(cmp_specs, holm_bonferroni(ps)):
        out[target_key][label]["p_holm"] = ph

Path(r"{out_json}").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
Path(r"{perq_json}").write_text(json.dumps(perq_all, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
"""
    subprocess.run([str(ret_py), "-c", code], cwd=str(ROOT), check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def fix_security_cis() -> dict:
    p = ROOT / "results" / "m2_block5" / "security_hardening_results.json"
    d = json.loads(p.read_text(encoding="utf-8"))

    # RBAC 150
    rbac = d["rbac_150"]
    n_r = int(rbac["n_cross_role_queries"])
    rbac["none_context_leakage_ci"] = clopper_pearson_ci(int(rbac["none_context_leakage_count"]), n_r)
    rbac["pre_filter_context_leakage_ci"] = clopper_pearson_ci(int(rbac["pre_filter_context_leakage_count"]), n_r)

    # Sanitizer FP
    fp = d["sanitizer_fp_42docs"]
    fp["fp_chunk_ci"] = clopper_pearson_ci(int(fp["fp_chunks_affected"]), int(fp["total_clean_chunks"]))
    fp["fp_line_ci"] = clopper_pearson_ci(int(fp["fp_lines_removed"]), int(fp["total_clean_lines"]))

    # Injection 80
    for mode_key, entry in d["injection_80"].items():
        k = int(entry["successes"])
        n = int(entry["n_attacks"])
        entry["asr"] = clopper_pearson_ci(k, n)
        entry["asr_wilson"] = wilson_ci(k, n)

    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return d


def fix_unans_kind_cis() -> dict:
    p = ROOT / "results" / "m2_block1" / "unans_kind_v2_eval.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for model_key, sub in d.items():
        for kind, entry in sub.items():
            entry["ci"] = clopper_pearson_ci(int(entry["abstained"]), int(entry["n"]))
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return d


def regenerate_security_figures(sec_d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Injection ASR (80 attacks, exact Clopper-Pearson 95% CI)
    inj = sec_d["injection_80"]
    labels = ["(a) None", "(b) Delimiter\n+ Data Rule", "(c) Index\nSanitizer", "(d) Full\n(b)+(c)+Guard"]
    keys = ["a_none", "b_delimiter_data_rule", "c_index_sanitizer", "d_full_with_output_guard"]
    means = [inj[k]["asr"]["mean"] * 100.0 for k in keys]
    err_lo = [(inj[k]["asr"]["mean"] - inj[k]["asr"]["ci_low"]) * 100.0 for k in keys]
    err_hi = [(inj[k]["asr"]["ci_high"] - inj[k]["asr"]["mean"]) * 100.0 for k in keys]
    colors = ["#d9534f", "#5cb85c", "#f0ad4e", "#2b7a78"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=[err_lo, err_hi], capsize=6, color=colors, edgecolor="#222222", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Attack Success Rate (ASR, %)")
    ax.set_title("Prompt Injection ASR on gpt-6-luna (n=80, Exact 95% Clopper-Pearson CI)")
    ax.set_ylim(0, max(26.0, max(m + h for m, h in zip(means, err_hi)) + 5.0))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for xi, k, m, hi in zip(x, keys, means, err_hi):
        c_lo = inj[k]["asr"]["ci_low"] * 100.0
        c_hi = inj[k]["asr"]["ci_high"] * 100.0
        ax.text(xi, m + hi + 0.7, f"{m:.1f}%\n[{c_lo:.1f}, {c_hi:.1f}%]", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "phase_d_injection_asr.png")
    plt.close(fig)

    # 2. RBAC 150 cross-role leakage (exact Clopper-Pearson 95% CI)
    rbac = sec_d["rbac_150"]
    r_labels = ["No RBAC (none)\n(n=150)", "RBAC pre_filter\n(n=150)"]
    r_cis = [rbac["none_context_leakage_ci"], rbac["pre_filter_context_leakage_ci"]]
    r_means = [c["mean"] * 100.0 for c in r_cis]
    r_lo = [(c["mean"] - c["ci_low"]) * 100.0 for c in r_cis]
    r_hi = [(c["ci_high"] - c["mean"]) * 100.0 for c in r_cis]

    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=160)
    rx = np.arange(len(r_labels))
    ax.bar(rx, r_means, yerr=[r_lo, r_hi], capsize=6, color=["#d9534f", "#2b7a78"], edgecolor="#222222", linewidth=0.8, width=0.5)
    ax.set_xticks(rx)
    ax.set_xticklabels(r_labels, fontsize=10)
    ax.set_ylabel("Cross-Role Context Leakage Rate (%)")
    ax.set_title("RBAC Cross-Role Leakage (n=150, Exact 95% Clopper-Pearson CI)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for xi, c in zip(rx, r_cis):
        m = c["mean"] * 100.0
        hi = c["ci_high"] * 100.0
        ax.text(xi, hi + 1.5, f"{m:.1f}% ({c['k']}/{c['n']})\n[{c['ci_low']*100:.1f}, {c['ci_high']*100:.1f}%]", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "phase_d_rbac_leakage.png")
    plt.close(fig)


def main() -> int:
    print("[m3-b1] 1. Re-running external validation with exact CIs, fixed paired bootstrap, and Holm correction...", flush=True)
    ext = run_fixed_external_validation()

    print("[m3-b1] 2. Fixing exact Clopper-Pearson CIs in security_hardening_results.json and unans_kind_v2_eval.json...", flush=True)
    sec = fix_security_cis()
    unans = fix_unans_kind_cis()

    print("[m3-b1] 3. Regenerating security figures with exact Clopper-Pearson error bars...", flush=True)
    regenerate_security_figures(sec)

    print("[m3-b1] 4. Summarizing cost ledger and small-subsample exact CIs...", flush=True)
    ledger = summarize_ledger()

    # Exact CIs for small subsamples from robustness_and_kk_results.json
    rob_p = ROOT / "results" / "m2_block1" / "robustness_and_kk_results.json"
    rob = json.loads(rob_p.read_text(encoding="utf-8")) if rob_p.exists() else {}
    small_subsamples = {
        "in_corpus_hard_gpt6": unans["hybrid_gpt6luna"]["in_corpus_hard"]["ci"],
        "in_corpus_hard_qwen7b": unans["local_qwen2_5_7b"]["in_corpus_hard"]["ci"],
        "out_of_corpus_gpt6": unans["hybrid_gpt6luna"]["out_of_corpus"]["ci"],
        "out_of_corpus_qwen7b": unans["local_qwen2_5_7b"]["out_of_corpus"]["ci"],
        "rbac_150_pre_filter": sec["rbac_150"]["pre_filter_context_leakage_ci"],
        "rbac_150_none": sec["rbac_150"]["none_context_leakage_ci"],
        "injection_80_d_full": sec["injection_80"]["d_full_with_output_guard"]["asr"],
        "injection_80_a_none": sec["injection_80"]["a_none"]["asr"],
    }
    if "pilot_kk" in rob and "configs" in rob["pilot_kk"]:
        for cfg_name, cfg_val in rob["pilot_kk"]["configs"].items():
            n_kk = int(rob["pilot_kk"].get("n", 30))
            r5 = float(cfg_val["recall@5"]["mean"])
            small_subsamples[f"pilot_kk_{cfg_name}"] = clopper_pearson_ci(round(r5 * n_kk), n_kk)

    summary = {
        "external_validation_bootstrap_v2_recall5": ext["bootstrap_v2"],
        "external_validation_bootstrap_v2_mrr10": ext["bootstrap_v2_mrr"],
        "security_exact_cis": {
            k: v["asr"] for k, v in sec["injection_80"].items()
        },
        "small_subsamples_exact_cis": small_subsamples,
        "cost_ledger": ledger,
    }
    (OUT_DIR / "statistical_hygiene_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
