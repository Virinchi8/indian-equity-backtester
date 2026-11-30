import numpy as np
import pytest

from backtester import engine, metrics as M, strategies as S, walkforward as W
from backtester.costs import CostModel
from backtester.synthetic import make_market


def test_synthetic_market_is_reproducible_and_well_formed():
    a, b = make_market(3), make_market(3)
    np.testing.assert_array_equal(np.nan_to_num(a.close), np.nan_to_num(b.close))
    assert not np.array_equal(np.nan_to_num(a.close), np.nan_to_num(make_market(4).close))
    assert (a.member.sum(1) == 50).all()                    # index is always 50 names
    assert not np.isnan(a.close[a.member]).any()            # members always trade
    assert (a.open[a.listed] > 0).all() and (a.close[a.listed] > 0).all()
    assert a.meta["n_delisted"] > 5


def test_delisted_names_lose_value_on_their_last_day():
    m = make_market(1, delist_rate=0.05)
    last = m.meta["last_day"]
    drops = [m.close[d, j] / m.close[d - 1, j] - 1 for j, d in enumerate(last) if d < m.T - 1]
    assert len(drops) > 5 and max(drops) < -0.3


def test_overnight_gap_is_a_share_of_the_daily_move():
    m = make_market(2, n_days=1500)
    g = np.log(m.open[1:] / m.close[:-1]); r = np.log(m.close[1:] / m.close[:-1])
    ok = np.isfinite(g) & np.isfinite(r)
    slope = np.polyfit(r[ok], g[ok], 1)[0]
    assert slope == pytest.approx(0.4, abs=0.05)


def _alpha_t(markets, strat_factory):
    ts, al = [], []
    for m in markets:
        ew = engine.run(m, S.equal_weight()); st = engine.run(m, strat_factory())
        a, _, t = M.alpha_beta(st.returns, ew.returns)
        ts.append(t); al.append(a)
    return np.mean(al), np.mean(ts)


def test_planted_momentum_signal_is_found(planted):
    a, t = _alpha_t(planted, lambda: S.momentum(252, 21, 15))
    assert a > 0.04 and t > 1.5


def test_null_world_shows_no_edge_for_any_strategy(null_world):
    for fac in (lambda: S.momentum(252, 21, 15), lambda: S.low_vol(63, 15), lambda: S.reversal(21, 15)):
        a, t = _alpha_t(null_world, fac)
        assert t < 1.5            # nothing to find; costs make the sign negative on average


def test_planted_edge_disappears_when_costs_are_inflated_enough(planted):
    m = planted[0]
    cheap = engine.run(m, S.reversal(5, 10), costs=CostModel().scaled(0.0))
    dear = engine.run(m, S.reversal(5, 10), costs=CostModel().scaled(4.0))
    assert dear.equity[-1] < cheap.equity[-1]
    assert M.sharpe(dear.returns) < M.sharpe(cheap.returns)


def test_survivorship_bias_is_measurable_and_in_the_expected_direction():
    """Same strategy, same prices: restricting to stocks still alive at the end overstates returns."""
    diff = []
    for s in range(6):
        m = make_market(s, delist_rate=0.08, terminal_drop=0.6)
        full = engine.run(m, S.equal_weight())
        surv = m.survivors_only()
        # survivors-only universe: "index members" = every survivor, i.e. what a naive data pull gives
        surv.member = surv.listed.copy()
        sv = engine.run(surv, S.equal_weight())
        diff.append(M.cagr(sv.equity) - M.cagr(full.equity))
    assert np.mean(diff) > 0.01


def test_walk_forward_has_no_leakage_from_the_future():
    m = make_market(0, signal_strength=0.4)
    grid = S.GRIDS["momentum"][:6]
    base = W.walk_forward(m, "momentum", S.momentum, grid)
    cut = base.folds[0].test[0]
    # replace everything from the first test day onwards with a different random world
    other = make_market(99, signal_strength=0.4)
    m2 = make_market(0, signal_strength=0.4)
    scale = m.close[cut - 1] / other.close[cut - 1]
    m2.close[cut:] = other.close[cut:] * scale
    m2.open[cut:] = other.open[cut:] * scale
    alt = W.walk_forward(m2, "momentum", S.momentum, grid)
    assert alt.folds[0].chosen == base.folds[0].chosen
    assert alt.folds[0].is_sharpe == pytest.approx(base.folds[0].is_sharpe, abs=1e-9)
    assert alt.folds[0].oos_return != pytest.approx(base.folds[0].oos_return)   # the future *did* change


def test_walk_forward_stitching_is_continuous_and_costs_are_paid():
    m = make_market(0, signal_strength=0.4)
    wf = W.walk_forward(m, "momentum", S.momentum, S.GRIDS["momentum"][:4])
    r = wf.oos_equity[1:] / wf.oos_equity[:-1] - 1
    assert len(wf.oos_equity) == len(wf.oos_dates)
    assert np.abs(r).max() < 0.15
    assert wf.oos_costs > 0 and wf.oos_equity[0] == pytest.approx(1e7)
    starts = [f.test[0] for f in wf.folds]
    assert all(b - a == 252 for a, b in zip(starts, starts[1:]))
    assert wf.folds[0].train[1] == wf.folds[0].test[0]       # train ends exactly where test begins


def test_single_config_walk_forward_matches_the_always_on_run():
    m = make_market(1, signal_strength=0.4)
    g = [dict(lookback=126, skip=5, k=10)]
    # scale-free costs: with a participation cap or sqrt impact, a bigger book trades differently
    # (a real capacity effect, but not what this test is about)
    cm = CostModel(max_participation=1e9, impact_k=0.0)
    wf = W.walk_forward(m, "momentum", S.momentum, g, costs=cm)
    full = engine.run(m, S.momentum(**g[0]), costs=cm)
    a = wf.folds[0].test[0]
    # after the first rebalance has put the book on, the stitched path tracks the always-on path
    k = 60
    r_wf = wf.oos_equity[k + 1:] / wf.oos_equity[k:-1]
    r_full = full.equity[a + k + 1: a + len(wf.oos_equity)] / full.equity[a + k: a + len(wf.oos_equity) - 1]
    n = min(len(r_wf), len(r_full))
    assert np.abs(r_wf[:n] - r_full[:n]).max() < 2e-4


def test_in_sample_winners_do_worse_out_of_sample_in_a_null_world():
    """Selection bias in one number: the configuration that won the training window has no edge afterwards."""
    gaps = []
    for s in range(6):
        m = make_market(s, signal_strength=0.0)
        wf = W.walk_forward(m, "momentum", S.momentum, S.GRIDS["momentum"])
        gaps += [f.is_sharpe - f.oos_sharpe for f in wf.folds]
    assert len(gaps) >= 30
    assert np.mean(gaps) > 0.1
    # and it is the *selection* that causes it: in-sample best of 18 beats the typical config in-sample
    m = make_market(0, signal_strength=0.0)
    wf = W.walk_forward(m, "momentum", S.momentum, S.GRIDS["momentum"])
    assert wf.hindsight_sharpe > np.median(wf.grid_sharpes)


def test_information_ratio_selection_is_reported_and_consistent():
    m = make_market(0, signal_strength=0.4)
    ew = engine.run(m, S.equal_weight())
    wf = W.walk_forward(m, "momentum", S.momentum, S.GRIDS["momentum"][:6], bench_returns=ew.returns)
    assert len(wf.grid_ir) == 6 and wf.ir_best in S.GRIDS["momentum"][:6]
    assert wf.ir_best_value == pytest.approx(np.nanmax(wf.grid_ir))
    assert len(wf.ir_best_returns) == m.T - 1 - 300
    assert W.walk_forward(m, "momentum", S.momentum, S.GRIDS["momentum"][:2]).grid_ir is None


def test_deflation_uses_active_returns_so_market_beta_is_not_mistaken_for_skill():
    """In a null world every long-only strategy has a positive Sharpe from market drift alone."""
    m = make_market(2, signal_strength=0.0)
    ew = engine.run(m, S.equal_weight())
    wf = W.walk_forward(m, "momentum", S.momentum, S.GRIDS["momentum"], bench_returns=ew.returns)
    assert wf.hindsight_sharpe > 0.8                       # looks like skill ...
    dsr, _ = M.deflated_sharpe(wf.ir_best_returns, wf.grid_ir)
    assert dsr < 0.9                                       # ... but is not, against the benchmark
