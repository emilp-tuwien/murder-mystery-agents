import pytest

from analysis import stats
from analysis.metrics import entropy, gini


def test_fisher_matches_pilot_example():
    r = stats.two_proportions(4, 5, 2, 5)
    assert r["fisher_p"] == pytest.approx(0.5238, abs=1e-3)
    lo, hi = r["risk_difference_ci95"]
    assert lo < 0.4 < hi


def test_chance_solve_rate_seven_suspects():
    ch = stats.chance_solve_rate(7)
    assert ch["with_ties"] == pytest.approx(0.229, abs=0.002)  # old Monte-Carlo value
    assert ch["unique"] < ch["with_ties"]
    assert ch["innocent_vote_accuracy"] == pytest.approx(1 / 6)


def test_exact_binomial_vs_chance():
    r = stats.binomial_vs_chance(4, 5, 0.229)
    assert r["p_greater"] == pytest.approx(0.0114, abs=1e-3)


def test_wilson_ci_bounds():
    lo, hi = stats.wilson_ci(0, 5)
    assert lo == 0 and 0.4 < hi < 0.45


def test_gini_counts_zero_suspects():
    assert gini([5, 0, 0, 0, 0, 0, 0]) == pytest.approx(6 / 7)
    assert gini([2, 2, 2]) == 0
    assert entropy([1, 1, 1, 1]) == pytest.approx(1.0)


def test_cohen_kappa():
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.0)


def test_mann_whitney_and_wilcoxon_shapes():
    mw = stats.mann_whitney([1, 2, 3, 4], [5, 6, 7, 8])
    assert mw["p"] < 0.05 and mw["rank_biserial"] == -1
    assert stats.wilcoxon_vs([0.5, 0.6, 0.7, 0.8, 0.9, 0.55], 1 / 6)["p"] < 0.05


def test_mde_decreases_with_n():
    assert stats.mde_two_proportions(100, 0.5) < stats.mde_two_proportions(24, 0.5)
