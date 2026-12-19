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

    # 5. Phase D & Block 5 security + Mission 3 Block 1 exact binomial CIs
    sec_d = _load_json("results/report_security_2026-12-19/security_results.json")
    check_substr("docs/results_summary.md", "RBAC pre_filter public R@5", f"{sec_d['rbac']['pre_filter']['auth_public_recall@5']:.3f}")
    check_substr("docs/results_summary.md", "RBAC post_filter public R@5", f"{sec_d['rbac']['post_filter']['auth_public_recall@5']:.3f}")

    sec_h = _load_json("results/m2_block5/security_hardening_results.json")
    inj_d_hi = sec_h["injection_80"]["d_full_with_output_guard"]["asr"]["ci_high"]
    checks.append(("results/m2_block5 :: 0/80 CI high > 0.04 (not [0,0])", inj_d_hi > 0.04, f"ci_high={inj_d_hi}"))
    sec_doc = _read_doc("docs/security_hardening_report.md")
    checks.append(("docs/security_hardening_report.md :: no degenerate [0.0%, 0.0%]", "[0.0%, 0.0%]" not in sec_doc, "must use exact binomial CI"))
    check_substr("docs/security_hardening_report.md", "0/80 exact CI [0.0%, 4.5%]", "[0.0%, 4.5%]")
    check_substr("docs/security_hardening_report.md", "0/150 RBAC exact CI [0.0%, 2.4%]", "[0.0%, 2.4%]")

    # 6. Paired bootstrap n=68 and Holm correction on external validation
    bv2 = ev.get("bootstrap_v2", {})
    all_n68 = bool(bv2) and all(v.get("n") == 68 and "p_holm" in v for v in bv2.values())
    checks.append(("results/m2_block2 :: paired bootstrap n=68 + p_holm", all_n68, f"ns={[v.get('n') for v in bv2.values()]}"))
    check_substr("docs/external_validation.md", "Holm p_holm column", "p_holm")

    # 7. Cost ledger integrity (records vs api_calls)
    sys.path.insert(0, str(ROOT))
    from rag_lab.cost_ledger import summarize_ledger
    led = summarize_ledger()
    checks.append(("results/cost_ledger.jsonl :: api_calls > records", led["total_api_calls"] > led["total_records"] >= 49, f"records={led['total_records']}, api_calls={led['total_api_calls']}, cost=${led['total_cost_usd']:.4f}"))

    # 8. Mission 6 unified latency definitions & cross-doc consistency
    lat = _load_json("results/m6/canonical_latencies.json")["canonical_numbers"]
    wu = _load_json("results/m6/gpu_warmup_3x30q.json")["runs"]
    r1_e2e_ttft = f"{wu['avatar_off_run1']['e2e_ttft_p50_ms']:.1f}"
    r2_e2e_ttft = f"{wu['avatar_off_run2']['e2e_ttft_p50_ms']:.1f}"
    r1_e2e_tot = f"{wu['avatar_off_run1']['e2e_total_p50_ms']:,.1f}".replace(",", " ")
    av_on_e2e = f"{lat['local_avatar_on_cpu_rerank']['e2e_ttft_p50_ms']:,.1f}".replace(",", " ")
    vk_tot = f"{lat['hybrid_voice_kiosk_gpt6']['e2e_total_p50_ms']:,.1f}".replace(",", " ")
    edge_ttfa = f"{lat['tts_edge_ru_20']['tts_ttfa_p50_ms']:,.1f}".replace(",", " ")
    sapi_ttfa = f"{lat['tts_sapi5_irina_20']['tts_ttfa_p50_ms']:.1f}"

    for doc_rel in ("docs/metrics_definitions.md", "docs/kiosk_runbook.md", "docs/results_final.md", "docs/DEFENSE_START_HERE.md", "docs/defense_qa.md", "docs/supervisor_brief.md", "docs/chapter_drafts/03_results.md"):
        check_substr(doc_rel, "GPU warmup e2e_ttft_p50_ms (Run 1)", r1_e2e_ttft)
    for doc_rel in ("docs/metrics_definitions.md", "docs/kiosk_runbook.md", "docs/results_final.md", "docs/DEFENSE_START_HERE.md", "docs/defense_qa.md", "docs/supervisor_brief.md", "docs/chapter_drafts/03_results.md"):
        check_substr(doc_rel, "Avatar-ON CPU e2e_ttft_p50_ms", av_on_e2e)
    check_substr("docs/metrics_definitions.md", "GPU warmup e2e_ttft_p50_ms (Run 2)", r2_e2e_ttft)
    check_substr("docs/metrics_definitions.md", "GPU warmup e2e_total_p50_ms (Run 1)", r1_e2e_tot)
    check_substr("docs/metrics_definitions.md", "Hybrid voice_kiosk e2e_total_p50_ms", vk_tot)
    check_substr("docs/metrics_definitions.md", "Edge-TTS tts_ttfa_p50_ms", edge_ttfa)
    check_substr("docs/metrics_definitions.md", "SAPI5 tts_ttfa_p50_ms", sapi_ttfa)
    check_substr("docs/results_final.md", "Preliminary unanswerable marker", "предварительные")
    check_substr("docs/limitations_statement_ru.md", "Coarse vs subtle errors caveat", "не отражают тонкие")

    failed = [c for c in checks if not c[1]]
    for name, ok, info in checks:
        mark = "OK" if ok else "FAIL"
        print(f"[{mark}] {name} ({info})")
    print(f"\nverify_claims: {len(checks) - len(failed)}/{len(checks)} passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
