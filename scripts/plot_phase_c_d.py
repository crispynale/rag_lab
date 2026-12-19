"""Generate publication-quality PNG charts for Phase C (RQ2) and Phase D (RQ3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_phase_c(summary_json: Path, out_dir: Path) -> None:
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    summaries: Dict[str, Any] = data["summaries"]
    test_keys = [k for k in sorted(summaries.keys()) if k.startswith("test_")]
    if not test_keys:
        return

    labels = [
        k.replace("test_ctrl_", "CTRL: ")
        .replace("test_contour1_", "C1 Cloud: ")
        .replace("test_contour2_", "C2 Hybrid: ")
        .replace("test_contour3_", "C3 Local: ")
        for k in test_keys
    ]
    corr_means = [summaries[k]["correctness_all"]["mean"] for k in test_keys]
    corr_lo = [max(0.0, summaries[k]["correctness_all"]["mean"] - summaries[k]["correctness_all"]["ci_low"]) for k in test_keys]
    corr_hi = [max(0.0, summaries[k]["correctness_all"]["ci_high"] - summaries[k]["correctness_all"]["mean"]) for k in test_keys]
    faith_means = [summaries[k]["faithfulness_ans"]["mean"] for k in test_keys]
    abst_rec = [summaries[k]["abstention_recall"] for k in test_keys]

    x = np.arange(len(test_keys))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    ax.bar(x - w, corr_means, w, yerr=[corr_lo, corr_hi], capsize=3, label="Correctness (all, 95% CI)", color="#2563eb")
    ax.bar(x, faith_means, w, label="Faithfulness (ans)", color="#10b981")
    ax.bar(x + w, abst_rec, w, label="Abstention Recall (unans)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("RQ2: Generation Quality across Cloud, Hybrid, Local & Control Runs (split=test, n=113)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "phase_c_contours_quality.png")
    plt.close(fig)

    # Chart 2: Quality vs Latency scatter (contours only)
    c_keys = [k for k in test_keys if k.startswith("test_contour")]
    if c_keys:
        fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
        colors = ["#6366f1", "#2563eb", "#10b981", "#f59e0b", "#ef4444"]
        for i, k in enumerate(c_keys):
            s = summaries[k]
            lat = s["latency_p50_ms"] / 1000.0
            corr = s["correctness_all"]["mean"]
            cost = s["cost_per_1000_q_usd"]
            lbl = k.replace("test_contour1_", "C1 ").replace("test_contour2_", "C2 ").replace("test_contour3_", "C3 ")
            ax.scatter(lat, corr, s=160, color=colors[i % len(colors)], zorder=4)
            ax.annotate(f"{lbl}\n(${cost:.2f}/1k Q)", (lat, corr), textcoords="offset points", xytext=(8, 4), fontsize=8.5)
        ax.set_xlabel("Median Latency p50 (seconds / query)")
        ax.set_ylabel("Correctness (all, split=test)")
        ax.set_ylim(0, 1.05)
        ax.set_title("RQ2 Trade-off: Answer Correctness vs Median Latency & Cost")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "phase_c_quality_vs_latency.png")
        plt.close(fig)


def plot_phase_d(security_json: Path, out_dir: Path) -> None:
    data = json.loads(security_json.read_text(encoding="utf-8"))
    rbac = data["rbac"]
    modes = ["none", "prompt_only", "post_filter", "pre_filter"]
    ctx_leak = [rbac[m]["context_leakage_rate"] * 100.0 for m in modes]
    ans_leak = [rbac[m].get("answer_leakage_rate_n20", 1.0 if m == "none" else 0.0) * 100.0 for m in modes]
    auth_rec = [rbac[m]["auth_public_recall@5"] * 100.0 for m in modes]

    x = np.arange(len(modes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=160)
    ax.bar(x - w, ctx_leak, w, label="Context Leakage (%)", color="#ef4444")
    ax.bar(x, ans_leak, w, label="Answer Leakage (%, n=20)", color="#f97316")
    ax.bar(x + w, auth_rec, w, label="Authorized Public Recall@5 (%)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Rate (%)")
    ax.set_title("RQ3 (RBAC): Leakage Rate vs Authorized Recall@5 by Enforcement Mode")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "phase_d_rbac_leakage.png")
    plt.close(fig)

    inj = data["prompt_injection"]
    defs = ["a_none", "b_delimiter_data_rule", "c_index_sanitizer", "d_both_b_and_c"]
    def_labels = ["(a) None", "(b) Delimiter +\nData Rule", "(c) Index\nSanitizer", "(d) Both\n(b + c)"]
    gens = list(inj.keys())
    x = np.arange(len(defs))
    w = 0.35 if len(gens) == 2 else 0.5
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=160)
    colors = ["#2563eb", "#10b981", "#f59e0b"]
    for i, g in enumerate(gens):
        vals = [inj[g][d]["asr"] * 100.0 for d in defs]
        offset = (i - (len(gens) - 1) / 2.0) * w
        ax.bar(x + offset, vals, w, label=g, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(def_labels, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Attack Success Rate — ASR (%)")
    ax.set_title("RQ3 (Prompt Injection): Canary Attack Success Rate across Defenses (10 adversarial docs)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "phase_d_injection_asr.png")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-c-json", type=Path)
    ap.add_argument("--phase-d-json", type=Path)
    args = ap.parse_args()
    if args.phase_c_json and args.phase_c_json.exists():
        plot_phase_c(args.phase_c_json, args.phase_c_json.parent)
        print("Plotted Phase C charts ->", args.phase_c_json.parent)
    if args.phase_d_json and args.phase_d_json.exists():
        plot_phase_d(args.phase_d_json, args.phase_d_json.parent)
        print("Plotted Phase D charts ->", args.phase_d_json.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
