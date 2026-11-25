"""Tests for eval/stats.py (T9)."""

from __future__ import annotations

import math

from eval.stats import bin_gap, ece, mcnemar_exact, paired_bootstrap, reliability, wilson_ci


def test_wilson_ci_known_values():
    lo, hi = wilson_ci(8, 10)
    assert math.isclose(lo, 0.4902, abs_tol=1e-3) and math.isclose(hi, 0.9433, abs_tol=1e-3)
    assert wilson_ci(0, 0) == (None, None)
    assert wilson_ci(0, 20)[0] == 0.0


def test_mcnemar_exact():
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 6 + [False] * 4  # b right on 6 discordant cases, a never
    result = mcnemar_exact(a, b)
    assert (result["a_only"], result["b_only"]) == (0, 6)
    assert math.isclose(result["p_value"], 2 * (0.5 ** 6))
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_paired_bootstrap_identical_runs_give_zero():
    values = [0.1, 0.4, 0.2, 0.9]
    result = paired_bootstrap(values, values, lambda xs: sum(xs) / len(xs), resamples=200)
    assert result == {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_reliability_bins_counts_and_small_cell_flag():
    pairs = [(0.8, True)] * 40 + [(0.8, False)] * 10 + [(0.1, False)] * 5
    bins = {(b["low"], b["high"]): b for b in reliability(pairs)}
    high = bins[(0.7, 0.9)]
    assert high["n"] == 50 and math.isclose(high["observed"], 0.8) and not high["small_cell"]
    assert bins[(0.1, 0.2)]["small_cell"]
    assert math.isclose(ece(pairs), 5 / 55 * 0.1, abs_tol=1e-9)
    assert math.isclose(bin_gap(pairs, 0.7, 0.9)["gap"], 0.0, abs_tol=1e-9)
