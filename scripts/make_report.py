"""Generate Markdown report and matplotlib PNG figures from experiment plan results.

Usage:
    .venv-retrieval\\Scripts\\python.exe scripts/make_report.py --manifest results/debug_exp_plan_v1/plan_results.json --out-dir results/report_debug_2026-12-15 --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.metrics import compare_runs


def _load_metrics(out_root: Path, exp_id: str) -> Dict[str, Any]:
    return json.loads((out_root / exp_id / "metrics.json").read_text(encoding="utf-8"))


def _load_per_q(out_root: Path, exp_id: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with (out_root / exp_id / "per_question.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row: Dict[str, Any] = dict(r)
            row["answerable"] = str(r.get("answerable", "")).lower() == "true"
            for k in (
                "recall@1", "recall@3", "recall@5", "recall@10", "recall@20",
                "all_ev_recall@5", "all_ev_recall@10", "doc_recall@5", "doc_recall@10",
                "mrr@10", "ndcg@10",
            ):
                if k in r and r[k] != "":
                    row[k] = float(r[k])
            rows.append(row)
    return rows


def _total_latency_ms(metrics_obj: Dict[str, Any]) -> float:
    return round(sum(float(v) for v in (metrics_obj.get("avg_timings_ms") or {}).values()), 2)


def _plot_confirmatory_bar(comp: Dict[str, Any], out_root: Path, out_png: Path, debug: bool) -> None:
    labels = [r["label"] for r in comp["runs"]]
    metrics_keys = ["recall@5", "recall@10", "mrr@10", "ndcg@10"]
    x = np.arange(len(labels))
    width = 0.19

    fig, ax = plt.subplots(figsize=(max(7.5, 2.2 * len(labels)), 4.6))
    for i, mk in enumerate(metrics_keys):
        means = []
        err_low = []
        err_high = []
        for r in comp["runs"]:
            m = _load_metrics(out_root, r["exp_id"])["metrics"]["overall"][mk]
            means.append(m["mean"])
            err_low.append(max(0.0, m["mean"] - m["ci_low"]))
            err_high.append(max(0.0, m["ci_high"] - m["mean"]))
        ax.bar(
            x + (i - 1.5) * width,
            means,
            width,
            label=mk,
            yerr=[err_low, err_high],
            capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (95% bootstrap CI)")
    title_prefix = "[DEBUG / ОТЛАДОЧНЫЙ] " if debug else ""
    ax.set_title(f"{title_prefix}{comp['title']}")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_heatmap(entries: List[Dict[str, Any]], out_root: Path, out_png: Path, metric: str, debug: bool) -> None:
    ingests = sorted({e["ingest_run"] for e in entries})
    rets = sorted({e["retrieval_name"] for e in entries})
    if not ingests or not rets:
        return
    mat = np.full((len(ingests), len(rets)), np.nan)
    for e in entries:
        m = _load_metrics(out_root, e["exp_id"])["metrics"]["overall"][metric]["mean"]
        mat[ingests.index(e["ingest_run"]), rets.index(e["retrieval_name"])] = m

    fig, ax = plt.subplots(figsize=(max(6.5, 1.3 * len(rets) + 2.5), max(4.0, 0.55 * len(ingests) + 1.5)))
    im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(len(rets)))
    ax.set_xticklabels(rets, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(ingests)))
    ax.set_yticklabels(ingests, fontsize=8)
    for i in range(len(ingests)):
        for j in range(len(rets)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label=metric)
    title_prefix = "[DEBUG] " if debug else ""
    ax.set_title(f"{title_prefix}Exploratory Grid ({metric}): ingest × retrieval")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_quality_vs_latency(unique_exps: Dict[str, Dict[str, Any]], out_png: Path, debug: bool) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for exp_id, m in unique_exps.items():
        lat = _total_latency_ms(m)
        r5 = m["metrics"]["overall"]["recall@5"]["mean"]
        lbl = f"{m['retrieval_config']} ({m['ingest_run_id'].replace('c22_', '')})"
        ax.scatter(lat, r5, s=65)
        ax.annotate(lbl, (lat, r5), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Avg query latency (ms, sum of stages)")
    ax.set_ylabel("Recall@5")
    ax.set_ylim(0, 1.05)
    title_prefix = "[DEBUG / ОТЛАДОЧНЫЙ] " if debug else ""
    ax.set_title(f"{title_prefix}Quality vs Latency (Recall@5 vs ms/query)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate experiment report & PNG plots")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_root = Path(manifest["out_root"])
    is_debug = bool(args.debug or manifest.get("debug"))
    out_dir = args.out_dir or (ROOT / "results" / (f"report_debug_{date.today().isoformat()}" if is_debug else f"report_{date.today().isoformat()}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect unique metrics
    unique_metrics: Dict[str, Dict[str, Any]] = {}
    all_grid_entries: List[Dict[str, Any]] = []
    seen_grid = set()
    for comp in manifest.get("confirmatory", []):
        for r in comp["runs"]:
            eid = r["exp_id"]
            if eid not in unique_metrics:
                unique_metrics[eid] = _load_metrics(out_root, eid)
            gk = (r["ingest_run"], Path(r["retrieval_config"]).stem)
            if gk not in seen_grid:
                seen_grid.add(gk)
                all_grid_entries.append({"ingest_run": r["ingest_run"], "retrieval_name": gk[1], "exp_id": eid})
    for e in manifest.get("exploratory", []):
        eid = e["exp_id"]
        if eid not in unique_metrics:
            unique_metrics[eid] = _load_metrics(out_root, eid)
        gk = (e["ingest_run"], e["retrieval_name"])
        if gk not in seen_grid:
            seen_grid.add(gk)
            all_grid_entries.append(e)

    # Plots
    for comp in manifest.get("confirmatory", []):
        _plot_confirmatory_bar(comp, out_root, out_dir / f"fig_{comp['id']}.png", is_debug)
    _plot_heatmap(all_grid_entries, out_root, out_dir / "fig_exploratory_heatmap.png", "recall@5", is_debug)
    _plot_quality_vs_latency(unique_metrics, out_dir / "fig_quality_vs_latency.png", is_debug)

    lines: List[str] = []
    if is_debug:
        lines.extend([
            "# [ОТЛАДОЧНЫЙ ОТЧЁТ — НЕ ДЛЯ ОСНОВНЫХ РАЗДЕЛОВ ДИССЕРТАЦИИ]",
            "",
            "> **ВНИМАНИЕ:** Этот отчёт построен в режиме `--debug` на отладочном наборе (`smoke_goldset.jsonl`). "
            "Результаты предназначены исключительно для проверки работоспособности пайплайна и графиков.",
            "",
        ])
    else:
        lines.append(f"# Отчёт по экспериментам (`{manifest['plan_id']}`)")
        lines.append("")

    lines.extend([
        f"- **Дата:** {date.today().isoformat()}",
        f"- **Goldset:** `{manifest['goldset_path']}` (`sha256={manifest['goldset_sha256'][:16]}...`)",
        f"- **Уникальных прогонов:** {len(unique_metrics)}",
        "",
        "## Подтверждающие сравнения (P1–P7)",
        "",
    ])

    for comp in manifest.get("confirmatory", []):
        lines.append(f"### {comp['title']} (split=`{comp['split']}`)")
        lines.append("")
        lines.append(f"![{comp['id']}](fig_{comp['id']}.png)")
        lines.append("")
        lines.append("| Вариант | Ingest | Retrieval | Cov | R@5 (осн / строг) | R@10 (осн) | MRR@10 (осн / строг) | nDCG@10 | Latency (ms) | VRAM (MB) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in comp["runs"]:
            m = unique_metrics[r["exp_id"]]
            ov = m["metrics"]["overall"]
            st = m["metrics"].get("overall_strict") or ov
            lat = _total_latency_ms(m)
            lines.append(
                f"| `{r['label']}` | `{r['ingest_run']}` | `{m['retrieval_config']}` | "
                f"{m['evidence_coverage']['coverage']:.3f} | "
                f"{ov['recall@5']['mean']:.3f} / {st['recall@5']['mean']:.3f} | "
                f"{ov['recall@10']['mean']:.3f} | "
                f"{ov['mrr@10']['mean']:.3f} / {st['mrr@10']['mean']:.3f} | "
                f"{ov['ndcg@10']['mean']:.3f} | {lat:.1f} | {m['peak_vram_mb']:.1f} |"
            )

        # Paired bootstrap comparisons vs first run in comparison with Holm-Bonferroni correction
        if len(comp["runs"]) >= 2:
            base_r = comp["runs"][0]
            base_pq = _load_per_q(out_root, base_r["exp_id"])
            raw_cmps = []
            for other_r in comp["runs"][1:]:
                oth_pq = _load_per_q(out_root, other_r["exp_id"])
                for mk in ("recall@5", "mrr@10", "ndcg@10"):
                    cmp = compare_runs(base_pq, oth_pq, metric=mk, n_boot=1000, seed=42)
                    raw_cmps.append((other_r["label"], mk, cmp))
            # Holm step-down correction within this comparison family
            m_tests = len(raw_cmps)
            order = sorted(range(m_tests), key=lambda i: raw_cmps[i][2]["p_value"])
            p_holm = [1.0] * m_tests
            running_max = 0.0
            for rank_i, orig_i in enumerate(order):
                adj = min(1.0, raw_cmps[orig_i][2]["p_value"] * (m_tests - rank_i))
                running_max = max(running_max, adj)
                p_holm[orig_i] = round(running_max, 4)

            lines.append("")
            lines.append(f"**Парный bootstrap (1000 ресэмплов) относительно `{base_r['label']}` (с поправкой Холма):**")
            lines.append("")
            lines.append("| Сравнение | Метрика | Δ (B − A) | 95% CI | p-value | p-Holm |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for idx_c, (oth_lbl, mk, cmp) in enumerate(raw_cmps):
                lines.append(
                    f"| `{oth_lbl}` vs `{base_r['label']}` | `{mk}` | "
                    f"{cmp['diff_mean']:+.4f} | [{cmp['ci_low']:+.4f}, {cmp['ci_high']:+.4f}] | "
                    f"{cmp['p_value']:.4f} | {p_holm[idx_c]:.4f} |"
                )
        lines.append("")

    # Quality vs Latency & Heatmap
    lines.extend([
        "## Качество против задержки",
        "",
        "![Quality vs Latency](fig_quality_vs_latency.png)",
        "",
        "## Разведочный анализ (тепловая карта ingest × retrieval)",
        "",
        "![Exploratory Heatmap](fig_exploratory_heatmap.png)",
        "",
    ])

    # Slices by language & question_type for the best Recall@5 config
    best_eid = max(unique_metrics.keys(), key=lambda k: unique_metrics[k]["metrics"]["overall"]["recall@5"]["mean"])
    best_m = unique_metrics[best_eid]
    lines.extend([
        f"## Разрезы по языку и типу вопроса (лучшая конфигурация: `{best_eid}`)",
        "",
        "### По языку вопроса",
        "",
        "| Язык | n | R@5 | R@10 | MRR@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for lang, vals in sorted((best_m["metrics"].get("by_language") or {}).items()):
        lines.append(
            f"| `{lang}` | {vals['n']} | {vals['recall@5']:.3f} | {vals['recall@10']:.3f} | "
            f"{vals['mrr@10']:.3f} | {vals['ndcg@10']:.3f} |"
        )
    lines.extend([
        "",
        "### По типу вопроса",
        "",
        "| Тип вопроса | n | R@5 | R@10 | MRR@10 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for qt, vals in sorted((best_m["metrics"].get("by_question_type") or {}).items()):
        lines.append(
            f"| `{qt}` | {vals['n']} | {vals['recall@5']:.3f} | {vals['recall@10']:.3f} | "
            f"{vals['mrr@10']:.3f} | {vals['ndcg@10']:.3f} |"
        )

    clm = best_m["metrics"].get("cross_lingual_modes") or {}
    if clm.get("n", 0) > 0:
        lines.extend([
            "",
            f"### Кросс-язычный разрез (n={clm['n']}): `pair` (с парой / `alt_evidence`) vs `source_only` (строгий)",
            "",
            "| Режим | R@5 | R@10 | Doc R@5 | MRR@10 | nDCG@10 |",
            "|---|---:|---:|---:|---:|---:|",
            f"| `pair` | {clm['pair']['recall@5']:.3f} | {clm['pair']['recall@10']:.3f} | {clm['pair']['doc_recall@5']:.3f} | {clm['pair']['mrr@10']:.3f} | {clm['pair']['ndcg@10']:.3f} |",
            f"| `source_only` | {clm['source_only']['recall@5']:.3f} | {clm['source_only']['recall@10']:.3f} | {clm['source_only']['doc_recall@5']:.3f} | {clm['source_only']['mrr@10']:.3f} | {clm['source_only']['ndcg@10']:.3f} |",
        ])

    rep_path = out_dir / "report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report generated -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
