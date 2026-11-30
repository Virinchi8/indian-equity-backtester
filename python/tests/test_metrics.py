import math

import numpy as np
import pytest

from backtester import metrics as M


def test_sharpe_hand_value_and_scaling():
    r = np.array([0.01, -0.01, 0.02, 0.0, 0.005])
    assert M.sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert M.sharpe(2 * r) == pytest.approx(M.sharpe(r))           # scale invariant
    assert M.sharpe(r, rf=0.06) < M.sharpe(r)


def test_sharpe_of_constant_returns_is_nan_not_inf():
    assert math.isnan(M.sharpe(np.full(10, 0.001)))


def test_sortino_ignores_upside_volatility():
    base = np.array([0.01, -0.01] * 50)
    up = base.copy(); up[::2] = 0.05
    assert M.sortino(up) > M.sortino(base)


def test_max_drawdown_hand_value():
    eq = np.array([100, 120, 90, 110, 80, 130.0])
    assert M.max_drawdown(eq) == pytest.approx(80 / 120 - 1)
    assert M.drawdown(eq)[-1] == 0.0
    assert M.max_drawdown(np.array([1.0, 2, 3])) == 0.0


def test_equity_curve_roundtrip_and_cagr():
    r = np.full(252, 0.0005)
    eq = M.equity_curve(r)
    assert eq[0] == 1.0 and len(eq) == 253
    assert M.cagr(eq) == pytest.approx((1.0005) ** 252 - 1)


def test_alpha_beta_recovers_planted_values():
    rng = np.random.default_rng(0)
    b = rng.normal(0.0004, 0.01, 4000)
    r = 0.0002 + 1.3 * b + rng.normal(0, 0.002, 4000)
    a, beta, t = M.alpha_beta(r, b)
    assert beta == pytest.approx(1.3, abs=0.02)
    assert a == pytest.approx(0.0002 * 252, abs=0.02)
    assert t > 2


def test_bootstrap_ci_brackets_the_estimate_and_widens_with_less_data():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0006, 0.01, 2000)
    lo, hi, _ = M.block_bootstrap_sharpe(r, seed=3)
    assert lo < M.sharpe(r) < hi
    lo2, hi2, _ = M.block_bootstrap_sharpe(r[:250], seed=3)
    assert hi2 - lo2 > 1.4 * (hi - lo)


def test_bootstrap_ci_coverage_is_roughly_nominal():
    rng = np.random.default_rng(11)
    true_sr = 0.0005 / 0.01 * math.sqrt(252)
    hits = 0
    n_rep = 120
    for i in range(n_rep):
        r = rng.normal(0.0005, 0.01, 750)
        lo, hi, _ = M.block_bootstrap_sharpe(r, n_boot=400, seed=i)
        hits += lo <= true_sr <= hi
    assert 0.85 <= hits / n_rep <= 0.995


def test_block_bootstrap_is_wider_than_iid_for_autocorrelated_returns():
    rng = np.random.default_rng(2)
    e = rng.normal(0, 0.01, 3000)
    r = np.empty_like(e); r[0] = e[0]
    for i in range(1, len(e)):
        r[i] = 0.4 * r[i - 1] + e[i]
    l1, h1, _ = M.block_bootstrap_sharpe(r, block=1, seed=0)
    l21, h21, _ = M.block_bootstrap_sharpe(r, block=21, seed=0)
    assert (h21 - l21) > (h1 - l1)


def test_psr_is_one_half_when_estimate_equals_benchmark_and_monotone():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0004, 0.01, 1000)
    sr = M.sharpe(r)
    assert M.prob_sharpe_gt(r, sr) == pytest.approx(0.5, abs=0.02)
    assert M.prob_sharpe_gt(r, 0.0) > M.prob_sharpe_gt(r, sr) > M.prob_sharpe_gt(r, 2 * sr)


def test_deflated_sharpe_shrinks_with_more_trials_and_equals_psr_for_one():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0006, 0.01, 1500)
    trials = lambda n: rng.normal(0.5, 0.5, n)
    d1, _ = M.deflated_sharpe(r, np.array([M.sharpe(r)]))
    assert d1 == pytest.approx(M.prob_sharpe_gt(r, 0.0))
    d10, s10 = M.deflated_sharpe(r, trials(10))
    d200, s200 = M.deflated_sharpe(r, trials(200))
    assert s200 > s10 > 0
    assert d200 < d10 < 1.0


def test_deflated_sharpe_of_best_of_many_noise_strategies_is_not_significant():
    rng = np.random.default_rng(5)
    rets = rng.normal(0, 0.01, (100, 1000))
    shs = np.array([M.sharpe(x) for x in rets])
    best = rets[np.argmax(shs)]
    assert M.prob_sharpe_gt(best, 0.0) > 0.9               # looks great on its own ...
    d, _ = M.deflated_sharpe(best, shs)
    assert d < 0.9 and d < M.prob_sharpe_gt(best, 0.0)      # ... and is not, once the search is counted


def test_summary_fields_and_turnover_cost_units():
    eq = M.equity_curve(np.full(504, 0.0004), 1e7)
    s = M.summary(eq, traded=np.full(504, 1e5), costs=2e4)
    assert s["years"] == pytest.approx(2.0)
    assert s["turnover_pa"] == pytest.approx(504 * 1e5 / 2 / eq.mean() / 2.0)
    assert s["cost_drag_pa"] == pytest.approx(2e4 / eq.mean() / 2.0)
    assert s["max_dd"] == 0.0


def test_appraisal_returns_remove_the_benchmark_exposure():
    rng = np.random.default_rng(0)
    b = rng.normal(0.0005, 0.01, 3000)
    r = 0.0001 + 1.4 * b + rng.normal(0, 0.003, 3000)
    a = M.appraisal_returns(r, b)
    assert abs(np.corrcoef(a, b)[0, 1]) < 1e-9
    assert a.mean() == pytest.approx(0.0001 + 0.0, abs=2e-4) or abs(a.mean()) < 1e-3
    pure_beta = 1.4 * b
    assert M.sharpe(M.appraisal_returns(pure_beta, b)) == pytest.approx(0.0, abs=1e-6) or \
        np.isnan(M.sharpe(M.appraisal_returns(pure_beta, b)))
