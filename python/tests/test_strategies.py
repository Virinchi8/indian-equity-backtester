import numpy as np
import pytest

from backtester import engine, strategies as S
from backtester.engine import View
from conftest import tiny_market


def market_with_paths(T, paths):
    c = np.array(paths, float).T
    return tiny_market(T, c.shape[1], close=c, open_=c.copy())


def weights_at(m, strat, t):
    return strat(View(m, t))


def test_momentum_buys_the_best_past_performers_and_skips_the_last_month():
    T = 300
    t = np.arange(T)
    up = 100 * np.exp(0.002 * t)                    # steady winner
    down = 100 * np.exp(-0.002 * t)
    flat = np.full(T, 100.0)
    # a stock that rose all year but crashed in the final 10 days: the skip window must hide the crash
    late = 100 * np.exp(0.003 * t); late[-10:] *= 0.3
    m = market_with_paths(T, [up, down, flat, late])
    w = weights_at(m, S.momentum(lookback=252, skip=21, k=2), T - 1)
    assert set(np.flatnonzero(w)) == {0, 3}          # 'late' still ranks top because skip=21 ignores the crash
    w0 = weights_at(m, S.momentum(lookback=252, skip=0, k=2), T - 1)
    assert set(np.flatnonzero(w0)) == {0, 2}           # without the skip the crash is visible: 'late' drops out
    assert w.sum() == pytest.approx(1.0) and np.allclose(w[w > 0], 0.5)


def test_momentum_needs_a_full_lookback_before_trading():
    m = market_with_paths(100, [np.linspace(100, 120, 100)] * 3)
    assert weights_at(m, S.momentum(252, 21, 2), 99).sum() == 0.0


def test_low_vol_buys_the_calm_names_not_the_wild_ones():
    rng = np.random.default_rng(0)
    T = 200
    sd = np.array([0.002, 0.005, 0.02, 0.04])
    paths = [100 * np.exp(np.cumsum(rng.normal(0, s, T))) for s in sd]
    m = market_with_paths(T, paths)
    w = weights_at(m, S.low_vol(window=63, k=2), T - 1)
    assert set(np.flatnonzero(w)) == {0, 1}


def test_reversal_buys_recent_losers():
    T = 60
    t = np.arange(T)
    paths = [100 * np.exp(0.01 * t), 100 * np.exp(-0.01 * t), np.full(T, 100.0)]
    m = market_with_paths(T, paths)
    w = weights_at(m, S.reversal(window=21, k=1), T - 1)
    assert np.flatnonzero(w).tolist() == [1]


def test_equal_weight_spreads_across_current_members_only():
    mem = np.ones((10, 4), bool); mem[:, 3] = False
    m = tiny_market(10, 4, member=mem)
    w = weights_at(m, S.equal_weight(), 5)
    assert w.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0])


def test_strategies_never_pick_more_than_k_and_ignore_names_without_data():
    from backtester.synthetic import make_market
    m = make_market(4, n_days=400, n_stocks=40, index_size=25)
    for strat in (S.momentum(100, 5, 7), S.low_vol(40, 7), S.reversal(10, 7)):
        w = weights_at(m, strat, 350)
        assert 0 < np.count_nonzero(w) <= 7
        assert w.sum() == pytest.approx(1.0)
        assert not w[~m.member[350]].any()           # only point-in-time members
        assert not w[np.isnan(m.close[350])].any()


def test_every_strategy_exposes_its_parameters():
    assert S.momentum(100, 5, 7).params == dict(name="momentum", lookback=100, skip=5, k=7)
    for fam, grid in S.GRIDS.items():
        f = S.FACTORIES[fam](**grid[0])
        assert f.params["name"] == fam


def test_no_decision_is_made_on_the_final_day_because_nothing_could_execute_it():
    from backtester.synthetic import make_market
    m = make_market(0, n_days=300, n_stocks=30, index_size=20)
    r = engine.run(m, S.equal_weight(), start=0, end=300, log_weights=True,
                   rebalance_days=np.array([100, 299]))
    assert [t for t, _ in r.weights] == [100]
    assert r.state.pending is None


def test_turnover_counts_both_sides():
    m = tiny_market(12, 1, price=100.0)
    calls = {"n": 0}

    def flip(v):
        calls["n"] += 1
        return np.array([1.0]) if calls["n"] == 1 else np.array([0.0])
    from backtester.costs import CostModel
    r = engine.run(m, flip, costs=CostModel().scaled(0.0), rebalance_days=np.array([1, 5]), capital=1e7)
    assert r.traded.sum() == pytest.approx(2e7)


def test_delisting_liquidation_costs_come_out_of_cash():
    from backtester.costs import CostModel
    c = np.full((8, 1), 100.0); c[5:, 0] = np.nan
    m = tiny_market(8, 1, close=c, open_=c.copy())
    cm = CostModel(half_spread=0, impact_k=0)
    r = engine.run(m, lambda v: np.array([1.0]), costs=cm, rebalance_days=np.array([1]), capital=1e7)
    assert r.state.cash == pytest.approx(1e7 - r.total_costs, rel=1e-12)
