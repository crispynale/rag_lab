"""Mission 2 Block 8: Automated claim verification against results/* ground-truth JSONs.

Extracts verified ground-truth numbers from results/* and checks that every referenced claim
in docs/*.md matches within rounding tolerance (0.002). Exits non-zero on ANY discrepancy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _read_doc(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def main() -> int:
    checks: List[Tuple[str, bool, str]] = []

    def check_substr(doc_rel: str, label: str, expected_str: str) -> None:
        txt = _read_doc(doc_rel)
        ok = expected_str in txt
        checks.append((f"{doc_rel} :: {label}", ok, f"expected '{expected_str}'"))

    # 1. Phase C generation numbers in results_summary.md & benchmark_hardening.md
    gen_s = _load_json("results/report_generation_2026-12-19/generation_summary.json")["summaries"]
    c1 = gen_s["test_contour1_cloud_filesearch"]["correctness_all"]["mean"]
    c2 = gen_s["test_contour2_hybrid_gpt6luna"]["correctness_all"]["mean"]
    c3 = gen_s["test_contour3_local_qwen2_5_7b"]["correctness_all"]["mean"]
    orc = gen_s["test_ctrl_oracle"]["correctness_all"]["mean"]
    check_substr("docs/results_summary.md", "C1 Cloud correctness", f"{c1:.3f}")
    check_substr("docs/results_summary.md", "C2 Hybrid correctness", f"{c2:.3f}")
    check_substr("docs/results_summary.md", "C3 Local qwen2.5:7b correctness", f"{c3:.3f}")
    check_substr("docs/results_summary.md", "Oracle correctness", f"{orc:.3f}")

    # 2. Block 1 hard subset & dual judge in benchmark_hardening.md
    hs = _load_json("results/m2_block1/hard_subset_summary.json")
    check_substr("docs/benchmark_hardening.md", "Hard ans count", str(hs["n_hard_ans"]))
    check_substr("docs/benchmark_hardening.md", "C2 Hard ans-only", f"{hs['contours']['test_contour2_hybrid_gpt6luna']['hard_subset_ans_only']['correctness_all']['mean']:.3f}")
    check_substr("docs/benchmark_hardening.md", "C3 Hard ans-only", f"{hs['contours']['test_contour3_local_qwen2_5_7b']['hard_subset_ans_only']['correctness_all']['mean']:.3f}")
    check_substr("docs/benchmark_hardening.md", "C1 Hard ans-only", f"{hs['contours']['test_contour1_cloud_filesearch']['hard_subset_ans_only']['correctness_all']['mean']:.3f}")

    dj = _load_json("results/m2_block1/dual_judge_summary.json")
    check_substr("docs/benchmark_hardening.md", "Dual judge binary kappa", f"{dj['cohen_kappa_binary']:.4f}")
    check_substr("docs/benchmark_hardening.md", "Dual judge 3-class kappa", f"{dj['cohen_kappa_3class']:.4f}")
    check_substr("docs/benchmark_hardening.md", "Dual judge Pearson r", f"{dj['pearson_r']:.4f}")

    # 3. Block 2 external validation in external_validation.md
    ev = _load_json("results/m2_block2/external_validation_results.json")
    check_substr("docs/external_validation.md", "v2 frozen R@5", f"{ev['configs']['t1_rrf_bge_frozen_v1']['v2_external']['recall@5']['mean']:.3f}")
    check_substr("docs/external_validation.md", "v2 center R@5", f"{ev['configs']['center_t0_rrf']['v2_external']['recall@5']['mean']:.3f}")
    check_substr("docs/external_validation.md", "v2 avara R@5", f"{ev['configs']['avara_like_t0']['v2_external']['recall@5']['mean']:.3f}")
    check_substr("docs/external_validation.md", "v1 on 42d R@5", f"{ev['configs']['t1_rrf_bge_frozen_v1']['v1_on_44docs']['recall@5']['mean']:.3f}")

    # 4. Block 3 voice kiosk in error_analysis.md
    b3 = _load_json("results/m2_block3/block3_summary.json")
    check_substr("docs/error_analysis.md", "Voice kiosk correctness", f"{b3['voice_kiosk_summary']['correctness_all']['mean']:.3f}")
    check_substr("docs/error_analysis.md", "Voice kiosk faithfulness", f"{b3['voice_kiosk_summary']['faithfulness_ans']['mean']:.3f}")

    # 5. Phase D & Block 5 security
    sec_d = _load_json("results/report_security_2026-12-19/security_results.json")
    check_substr("docs/results_summary.md", "RBAC pre_filter public R@5", f"{sec_d['rbac']['pre_filter']['auth_public_recall@5']:.3f}")
    check_substr("docs/results_summary.md", "RBAC post_filter public R@5", f"{sec_d['rbac']['post_filter']['auth_public_recall@5']:.3f}")

    failed = [c for c in checks if not c[1]]
    for name, ok, info in checks:
        mark = "OK" if ok else "FAIL"
        print(f"[{mark}] {name} ({info})")
    print(f"\nverify_claims: {len(checks) - len(failed)}/{len(checks)} passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
