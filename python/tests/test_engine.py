import numpy as np
import pytest

from backtester import engine, strategies as S
from backtester.costs import CostModel
from backtester.market import Market
from conftest import tiny_market

ZERO = CostModel().scaled(0.0)
CAP = 1e7


def hold(w):
    w = np.array(w, float)
    return lambda v: w.copy()


def test_buy_at_next_open_marks_at_close_hand_calculation():
    # decision at close of day 2, fill at OPEN of day 3 (=100), close day 3 = 110, close day 4 = 121
    c = np.full((8, 1), 100.0); c[3:, 0] = [110, 121, 121, 121, 121]
    o = c.copy(); o[3, 0] = 100.0; o[4, 0] = 110.0
    m = tiny_market(8, 1, close=c, open_=o)
    r = engine.run(m, hold([1.0]), costs=ZERO, rebalance_days=np.array([2]), capital=CAP)
    assert r.equity[2] == pytest.approx(CAP)                 # still cash at the decision close
    assert r.equity[3] == pytest.approx(CAP * 1.10)          # bought 100,000 shares at 100, close 110
    assert r.equity[4] == pytest.approx(CAP * 1.21)


def test_overnight_gap_cannot_be_captured():
    # stock gaps +10% at the open after the decision and then drifts flat: a close-based signal earns nothing
    c = np.full((8, 1), 100.0); c[3:, 0] = 110.0
    o = c.copy()
    m = tiny_market(8, 1, close=c, open_=o)
    r = engine.run(m, hold([1.0]), costs=ZERO, rebalance_days=np.array([2]), capital=CAP)
    assert r.equity[-1] == pytest.approx(CAP)


def test_constant_prices_equity_loss_equals_recorded_costs_exactly():
    m = tiny_market(30, 4, price=100.0)
    cm = CostModel()
    r = engine.run(m, S.equal_weight(), costs=cm, rebalance_days=np.array([2, 12, 22]), capital=CAP)
    assert r.equity[-1] == pytest.approx(CAP - r.total_costs, rel=1e-12)
    assert r.total_costs > 0
    # first trade: 4 x 25% buys; stamp duty exactly 0.015% of the traded value
    buy_value = r.traded[3]
    assert r.fees["stamp"].sum() == pytest.approx(0.00015 * buy_value, rel=1e-9)


def test_each_cost_component_matches_a_hand_calculation_for_one_trade():
    m = tiny_market(6, 1, price=50.0)
    cm = CostModel(half_spread=0.0, impact_k=0.0)           # isolate the statutory fees
    r = engine.run(m, hold([0.5]), costs=cm, rebalance_days=np.array([1]), capital=CAP)
    v = r.traded.sum()
    assert v == pytest.approx(0.5 * CAP, rel=1e-9)
    assert r.fees["stt"].sum() == pytest.approx(0.001 * v)
    assert r.fees["exchange"].sum() == pytest.approx(0.0000307 * v)
    assert r.slippage.sum() == 0.0
    assert r.fees["dp"].sum() == 0.0                        # a buy pays no DP charge


def test_slippage_is_charged_against_the_trader_on_both_sides():
    m = tiny_market(12, 1, price=100.0)
    cm = CostModel(stt=0, exch_txn=0, sebi=0, stamp_buy=0, ipft=0, dp_per_sell_scrip=0, gst=0,
                   half_spread=0.001, impact_k=0.0)
    calls = {"n": 0}

    def buy_then_sell(v):
        calls["n"] += 1
        return np.array([1.0]) if calls["n"] == 1 else np.array([0.0])
    r = engine.run(m, buy_then_sell, costs=cm, rebalance_days=np.array([1, 5]), capital=CAP)
    # buy pays 0.1% above the open (all cash buys 1/1.001 of the book), sell receives 0.1% below it
    assert r.equity[-1] == pytest.approx(CAP * 0.999 / 1.001, rel=1e-12)
    assert r.slippage.sum() == pytest.approx(CAP / 1.001 * 0.001 + CAP / 1.001 * 0.001 * 1.0, rel=1e-9)


def test_no_peeking_view_contains_only_rows_up_to_decision_day():
    seen = []

    def probe(v):
        seen.append((v.t, v.close.shape[0], v.open.shape[0], len(v.dates)))
        assert not v.close.flags.writeable and not v.open.flags.writeable
        with pytest.raises(ValueError):
            v.close[0, 0] = 1.0
        return np.zeros(v.close.shape[1])
    m = tiny_market(20, 2)
    engine.run(m, probe, costs=ZERO, rebalance_days=np.array([3, 9, 15]))
    assert seen == [(t, t + 1, t + 1, t + 1) for t in (3, 9, 15)]


@pytest.mark.parametrize("factory", [lambda: S.momentum(60, 5, 5), lambda: S.low_vol(40, 5),
                                      lambda: S.reversal(10, 5), S.equal_weight])
def test_truncation_invariance_future_data_never_changes_past_decisions(factory):
    """The strongest generic lookahead test: delete the future and every past weight must be identical."""
    from backtester.synthetic import make_market
    m = make_market(3, n_days=400, n_stocks=40, index_size=20)
    cut = 300
    full = engine.run(m, factory(), log_weights=True)
    part = engine.run(m.slice(0, cut), factory(), log_weights=True)
    lf = {t: w for t, w in full.weights if t < cut - 1}
    lp = {t: w for t, w in part.weights}
    assert set(lp) <= set(lf)
    for t in lp:
        np.testing.assert_array_equal(lf[t], lp[t])
    n = len(part.equity)
    np.testing.assert_allclose(full.equity[:n - 1], part.equity[:n - 1], rtol=1e-12)


def test_a_strategy_with_foresight_is_obviously_detected():
    """Sanity of the harness: smuggle in tomorrow's return through a closure and Sharpe explodes -
    so the truncation test above would have teeth if the engine leaked."""
    from backtester.synthetic import make_market
    m = make_market(2, n_days=500, n_stocks=40, index_size=30)

    def cheat(v):
        t = v.t
        nxt = np.log(m.close[min(t + 21, m.T - 1)] / m.close[t])       # month-ahead return, from the future
        w = np.zeros(m.N)
        ok = v.investable & np.isfinite(nxt)
        idx = np.flatnonzero(ok)[np.argsort(-nxt[ok])][:5]
        w[idx] = 0.2
        return w
    from backtester import metrics
    r = engine.run(m, cheat, costs=ZERO)
    honest = engine.run(m, S.momentum(60, 5, 5), costs=ZERO)
    assert metrics.sharpe(r.returns[100:]) > 3 * max(metrics.sharpe(honest.returns[100:]), 0.5)


def test_non_members_and_untradable_names_get_zero_weight():
    mem = np.ones((10, 3), bool); mem[:, 2] = False
    m = tiny_market(10, 3, member=mem)
    r = engine.run(m, hold([0.0, 0.0, 1.0]), costs=ZERO, rebalance_days=np.array([2]), log_weights=True)
    assert r.weights[0][1].sum() == 0.0 and r.equity[-1] == pytest.approx(CAP)


def test_weights_above_one_are_scaled_down_and_never_leverage():
    m = tiny_market(10, 2)
    r = engine.run(m, hold([0.9, 0.9]), costs=ZERO, rebalance_days=np.array([2]), log_weights=True)
    assert r.weights[0][1].sum() == pytest.approx(1.0)
    assert np.all(r.state.cash >= -1e-6)


def test_cash_never_goes_negative_with_costs():
    m = tiny_market(40, 5, price=100.0)
    r = engine.run(m, S.equal_weight(), costs=CostModel().scaled(5.0), rebalance_days=np.arange(2, 40, 3))
    assert r.state.cash >= -1e-6


def test_delisted_holding_is_sold_at_last_close_and_terminal_loss_is_realised():
    c = np.full((10, 2), 100.0)
    c[6:, 1] = np.nan                  # stock 1 stops trading after day 5 ...
    c[5, 1] = 50.0                     # ... having lost half its value on its last day
    o = c.copy()
    m = tiny_market(10, 2, close=c, open_=o)
    r = engine.run(m, hold([0.0, 1.0]), costs=ZERO, rebalance_days=np.array([1]), capital=CAP)
    assert r.equity[4] == pytest.approx(CAP)
    assert r.equity[5] == pytest.approx(CAP * 0.5)           # the loss is NOT avoided
    assert r.equity[-1] == pytest.approx(CAP * 0.5)
    assert r.state.shares[1] == 0.0 and r.state.cash == pytest.approx(CAP * 0.5)


def test_delisting_sale_pays_dp_and_stt():
    c = np.full((8, 1), 100.0); c[5:, 0] = np.nan
    m = tiny_market(8, 1, close=c, open_=c.copy())
    r = engine.run(m, hold([1.0]), costs=CostModel(half_spread=0, impact_k=0), rebalance_days=np.array([1]))
    assert r.fees["dp"].sum() == pytest.approx(15.34)
    assert r.fees["stt"].sum() > 0.001 * CAP * 1.9


def test_participation_cap_limits_trade_size_in_an_illiquid_name():
    m = tiny_market(12, 1, price=100.0, turnover=1e6)       # Rs 10 lakh a day
    cm = CostModel(max_participation=0.05)
    r = engine.run(m, hold([1.0]), costs=cm, rebalance_days=np.array([2]), capital=CAP)
    assert r.traded.sum() <= 0.05 * 1e6 + 1e-6
    assert r.state.cash > 0.9 * CAP


def test_no_trading_on_a_day_the_stock_does_not_trade():
    c = np.full((10, 2), 100.0); c[3, 1] = np.nan; o = c.copy()
    m = tiny_market(10, 2, close=c, open_=o)
    r = engine.run(m, hold([0.5, 0.5]), costs=ZERO, rebalance_days=np.array([2]), capital=CAP)
    assert r.state.shares[1] == 0.0 and r.state.shares[0] > 0   # untradable name skipped, not filled at NaN
    assert np.isfinite(r.equity).all()


def test_continuing_from_state_equals_one_long_run():
    from backtester.synthetic import make_market
    m = make_market(5, n_days=500, n_stocks=40, index_size=25)
    f = S.momentum(60, 5, 8)
    whole = engine.run(m, f, costs=CostModel(), capital=CAP)
    a = engine.run(m, f, costs=CostModel(), capital=CAP, start=0, end=300)
    b = engine.run(m, f, costs=CostModel(), start=299, end=500,
                   state=engine.State(a.state.cash, a.state.shares, None))
    np.testing.assert_allclose(b.equity[1:], whole.equity[300:], rtol=1e-9)


def test_monthly_schedule_uses_last_trading_day_of_each_month():
    d = np.arange(np.datetime64("2021-01-25"), np.datetime64("2021-04-05"))
    idx = engine.month_end_days(d)
    ends = [str(d[i]) for i in idx]
    assert ends == ["2021-01-31", "2021-02-28", "2021-03-31"]


def test_deterministic():
    from backtester.synthetic import make_market
    a = engine.run(make_market(7, n_days=300, n_stocks=30, index_size=20), S.momentum(60, 5, 5))
    b = engine.run(make_market(7, n_days=300, n_stocks=30, index_size=20), S.momentum(60, 5, 5))
    np.testing.assert_array_equal(a.equity, b.equity)
