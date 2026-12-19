"""Tests for Mission 3 Block 1: Statistical hygiene (exact binomial CIs, paired key alignment, Holm, cost ledger)."""

from __future__ import annotations

import math

from rag_lab.cost_ledger import summarize_ledger
from rag_lab.eval.metrics import (
    bootstrap_ci,
    clopper_pearson_ci,
    compare_runs,
    holm_bonferroni,
    wilson_ci,
)


def test_clopper_pearson_zero_of_80_is_not_zero_width():
    ci = clopper_pearson_ci(0, 80)
    assert ci["mean"] == 0.0
    assert ci["ci_low"] == 0.0
    # Exact upper bound: 1 - 0.025^(1/80) = 0.045064...
    expected_hi = 1.0 - (0.025 ** (1.0 / 80.0))
    assert math.isclose(ci["ci_high"], round(expected_hi, 4), abs_tol=1e-4)
    assert ci["ci_high"] > 0.04


def test_wilson_zero_of_80_is_not_zero_width():
    ci = wilson_ci(0, 80)
    assert ci["mean"] == 0.0
    assert ci["ci_low"] == 0.0
    assert ci["ci_high"] > 0.04


def test_clopper_pearson_all_ones_is_not_zero_width():
    ci = clopper_pearson_ci(68, 68)
    assert ci["mean"] == 1.0
    assert ci["ci_high"] == 1.0
    assert ci["ci_low"] < 0.96


def test_bootstrap_ci_uses_exact_binomial_for_binary_zeros():
    ci = bootstrap_ci([0.0] * 80)
    assert ci["mean"] == 0.0
    assert ci["ci_low"] == 0.0
    assert ci["ci_high"] > 0.04


def test_compare_runs_key_alignment_and_missing_answerable():
    run_a = [{"q_id": 1, "recall@5": 0.0}, {"q_id": "2 ", "recall@5": 1.0}, {"q_id": "3", "recall@5": 0.0}]
    run_b = [{"q_id": "1", "answerable": True, "recall@5": 1.0}, {"q_id": "2", "recall@5": 1.0}, {"q_id": "3", "recall@5": 1.0}]
    res = compare_runs(run_a, run_b, metric="recall@5", n_boot=500, seed=42)
    assert res["n"] == 3
    assert res["n_a"] == 3 and res["n_b"] == 3
    assert res["diff_mean"] > 0.5


def test_compare_runs_disjoint_keys_returns_zero_n():
    run_a = [{"q_id": "a1", "recall@5": 0.0}]
    run_b = [{"q_id": "b1", "recall@5": 1.0}]
    res = compare_runs(run_a, run_b, metric="recall@5")
    assert res["n"] == 0


def test_holm_bonferroni_step_down():
    adj = holm_bonferroni([0.001, 0.04, 0.03, 0.20])
    # Sorted: 0.001*4=0.004, 0.03*3=0.09, 0.04*2=0.08 -> max=0.09, 0.20*1=0.20
    assert adj == [0.004, 0.09, 0.09, 0.2]


def test_cost_ledger_records_vs_api_calls():
    s = summarize_ledger()
    assert s["total_records"] >= 49
    assert s["total_api_calls"] >= 4682
    assert s["total_api_calls"] > s["total_records"]
    assert s["total_cost_usd"] > 0.89
