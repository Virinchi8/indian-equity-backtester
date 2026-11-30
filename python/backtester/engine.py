"""Daily backtest engine.

Timeline for a decision on day t (this is the whole no-lookahead contract):

    close of t   : strategy sees data[0..t] only (a ``View``; later rows do not exist in it)
    open of t+1  : orders fill at open(t+1) +/- slippage, costs charged
    close of t+1 : portfolio marked to market

Long-only, cash earns ``cash_rate``.  Delisted holdings are sold at their last close.
Shares are fractional (prices are split-adjusted); position sizes are ~1% of a Rs 1 crore book,
so rounding to lots would add noise but not bias.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .costs import CostModel
from .market import Market

FEE_KEYS = ("stt", "exchange", "sebi", "stamp", "ipft", "gst", "brokerage", "dp")


class View:
    """What a strategy may see at decision time ``t``: rows 0..t, nothing later."""

    def __init__(self, m: Market, t: int):
        self.t = t
        self.dates = m.dates[: t + 1]
        self.symbols = m.symbols
        self.open = m.open[: t + 1]
        self.close = m.close[: t + 1]
        self.turnover = m.turnover[: t + 1]
        self.member = m.member[: t + 1]
        for a in ("open", "close", "turnover", "member", "dates"):
            getattr(self, a).flags.writeable = False  # views must not be mutated by a strategy

    @property
    def investable(self) -> np.ndarray:
        """Members today that traded today."""
        return self.member[-1] & np.isfinite(self.close[-1])


Strategy = Callable[[View], np.ndarray]


@dataclass
class State:
    cash: float
    shares: np.ndarray
    pending: np.ndarray | None = None  # target weights decided at the last close


@dataclass
class Result:
    dates: np.ndarray
    equity: np.ndarray
    traded: np.ndarray            # rupees traded (buy+sell) per day
    fees: dict[str, np.ndarray]
    slippage: np.ndarray          # rupees lost to price concession per day
    n_hold: np.ndarray
    state: State
    weights: list = field(default_factory=list)  # (t_decision, weights) log

    @property
    def returns(self) -> np.ndarray:
        e = self.equity
        return e[1:] / e[:-1] - 1.0

    @property
    def total_costs(self) -> float:
        return float(sum(v.sum() for v in self.fees.values()) + self.slippage.sum())


def month_end_days(dates: np.ndarray) -> np.ndarray:
    ym = dates.astype("datetime64[M]")
    return np.flatnonzero(np.r_[ym[1:] != ym[:-1], False])


def run(m: Market, strategy: Strategy, *, costs: CostModel | None = None, capital: float = 1e7,
        start: int = 0, end: int | None = None, rebalance_days: np.ndarray | None = None,
        cash_rate: float = 0.0, state: State | None = None, vol_window: int = 20,
        log_weights: bool = False) -> Result:
    """Run ``strategy`` over days ``[start, end)``.  Equity[0] is the value at close of ``start``.

    Passing ``state`` (from a previous ``Result``) continues an existing portfolio, which is how
    walk-forward stitching pays the cost of switching parameters."""
    costs = costs or CostModel()
    end = m.T if end is None else end
    if rebalance_days is None:
        rebalance_days = month_end_days(m.dates)
    rb = set(int(x) for x in rebalance_days)
    N = m.N
    st = state or State(cash=float(capital), shares=np.zeros(N))
    st = State(st.cash, st.shares.copy(), None if st.pending is None else st.pending.copy())
    n = end - start
    equity = np.zeros(n); traded = np.zeros(n); slip = np.zeros(n); nh = np.zeros(n, int)
    fees = {k: np.zeros(n) for k in FEE_KEYS}
    log: list = []
    daily_cash = (1.0 + cash_rate) ** (1 / 252) - 1.0
    close, open_, turn = m.close, m.open, m.turnover

    def mark(t: int) -> float:
        px = close[t]
        held = st.shares != 0
        return st.cash + float(np.sum(st.shares[held] * np.where(np.isfinite(px[held]), px[held], 0.0)))

    # day `start` only establishes the starting mark (and a decision, if it is a rebalance day)
    equity[0] = mark(start)
    for i in range(0, n):
        t = start + i
        if i > 0:
            # ---- open of t: execute orders decided at close of t-1 -------------------------
            st.cash *= 1.0 + daily_cash
            gone = (st.shares != 0) & ~np.isfinite(close[t])           # delisted / suspended
            if gone.any():
                last_px = np.array([close[:t, j][np.isfinite(close[:t, j])][-1] if gone[j] else 0.0
                                    for j in range(N)])
                proceeds = st.shares[gone] * last_px[gone]
                f = costs.fees(np.zeros(gone.sum()), proceeds)
                for k in FEE_KEYS:
                    fees[k][i] += f[k]
                st.cash += proceeds.sum() - sum(f.values())
                traded[i] += proceeds.sum()
                st.shares[gone] = 0.0
            if st.pending is not None:
                _execute(st, st.pending, t, open_, close, turn, costs, vol_window, fees, traded, slip, i)
                st.pending = None
            equity[i] = mark(t)
        nh[i] = int(np.count_nonzero(st.shares))
        # ---- close of t: decide ------------------------------------------------------------
        if t in rb and t < end - 1:
            v = View(m, t)
            w = np.asarray(strategy(v), dtype=float).copy()
            w = np.where(v.investable & np.isfinite(w) & (w > 0), w, 0.0)   # long-only, members only
            s = w.sum()
            if s > 1.0:
                w /= s
            st.pending = w
            if log_weights:
                log.append((t, w.copy()))
    return Result(m.dates[start:end], equity, traded, fees, slip, nh, st, log)


def _execute(st, w, t, open_, close, turn, costs, vol_window, fees, traded, slip, i):
    N = len(w)
    px = open_[t]
    tradable = np.isfinite(px)
    lo = max(0, t - vol_window)
    hist = close[lo:t]  # strictly before t: no peeking at today's close for the cost model
    with np.errstate(invalid="ignore", divide="ignore"):
        rets = np.diff(np.log(hist), axis=0)
        sigma = np.nan_to_num(np.nanstd(rets, axis=0), nan=0.02) if len(rets) > 2 else np.full(N, 0.02)
        adv = np.nan_to_num(np.nanmean(turn[lo:t], axis=0), nan=0.0)
    held_val = st.shares * np.where(tradable, px, 0.0)
    equity_open = st.cash + held_val.sum() + float(np.sum(st.shares[~tradable] *
                  np.nan_to_num(close[t - 1, ~tradable], nan=0.0)))
    target_val = np.where(tradable, w * equity_open, 0.0)
    delta = target_val - held_val
    delta[~tradable] = 0.0
    cap = costs.max_participation * adv
    big = np.abs(delta) > cap
    delta = np.where(big & (cap > 0), np.sign(delta) * cap, delta)
    delta = np.where(adv <= 0, 0.0, delta)
    sell_val = np.where(delta < 0, -delta, 0.0)
    buy_val = np.where(delta > 0, delta, 0.0)
    sl_s = costs.slippage_frac(sell_val, adv, sigma)
    sl_b = costs.slippage_frac(buy_val, adv, sigma)
    # sells first
    f_sell = costs.fees(np.zeros(N), sell_val)
    proceeds = float(np.sum(sell_val * (1 - sl_s)))
    cash = st.cash + proceeds - sum(f_sell.values())
    # then buys, scaled so cash never goes negative (all-in cost per rupee of buy value)
    unit = 1.0 + sl_b + costs.stt + costs.exch_txn + costs.sebi + costs.ipft + costs.stamp_buy \
        + costs.brokerage + costs.gst * (costs.brokerage + costs.exch_txn + costs.sebi)
    need = float(np.sum(buy_val * unit))
    scale = 1.0 if need <= max(cash, 0.0) else max(cash, 0.0) / need
    buy_val = buy_val * scale
    f_buy = costs.fees(buy_val, np.zeros(N))
    cash -= float(np.sum(buy_val * (1 + sl_b))) + sum(f_buy.values())
    # shares
    d_sh = np.zeros(N)
    nz = tradable & (px > 0)
    d_sh[nz] = (buy_val[nz] * (1 - 0.0) / px[nz] - sell_val[nz] / px[nz])
    st.shares = st.shares + d_sh
    st.shares[np.abs(st.shares) < 1e-9] = 0.0
    st.cash = cash
    for k in FEE_KEYS:
        fees[k][i] += f_sell[k] + f_buy[k]
    traded[i] += float(buy_val.sum() + sell_val.sum())
    slip[i] += float(np.sum(buy_val * sl_b) + np.sum(sell_val * sl_s))
