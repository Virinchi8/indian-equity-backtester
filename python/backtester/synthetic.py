"""Synthetic equity market with known ground truth.

Why it exists: with a market you built yourself you know whether a backtest is
telling the truth.  It has a market factor with volatility regimes, fat tails,
per-stock beta/vol, overnight gaps (so "trade at next open" differs from "trade
at the close"), delistings with terminal losses, and a *point-in-time index*
(the 50 largest listed stocks, reconstituted twice a year).

``signal_strength`` plants a persistent stock-specific drift (AR(1), half-life
~ 4 months).  Strength 0 is a null world in which no strategy has an edge, so
any "alpha" found there is overfitting or a bug.
"""
from __future__ import annotations

import numpy as np

from .market import Market


def make_market(seed: int = 0, n_stocks: int = 90, n_days: int = 2520, index_size: int = 50,
                signal_strength: float = 0.0, delist_rate: float = 0.03, start: str = "2010-01-04",
                terminal_drop: float = 0.5, overnight_share: float = 0.4) -> Market:
    """``delist_rate`` is the annual probability that a stock is delisted; delisted stocks lose
    ``terminal_drop`` of their value on the last trading day (they are held through it)."""
    rng = np.random.default_rng(seed)
    T, N = n_days, n_stocks
    # business days (Mon-Fri); holidays are not modelled
    all_days = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(int(T * 1.5), "D"))
    wd = (all_days.astype("datetime64[D]").astype(int) + 3) % 7  # 0=Mon
    dates = all_days[wd < 5][:T]

    # market factor: log-vol AR(1) regimes, student-t shocks
    logv = np.zeros(T); phi = 0.98
    for t in range(1, T):
        logv[t] = phi * logv[t - 1] + 0.12 * rng.standard_normal()
    sig_m = 0.0085 * np.exp(logv)  # ~0.85% daily, regime-dependent
    f = sig_m * rng.standard_t(5, T) / np.sqrt(5 / 3) + 0.0003

    beta = np.clip(rng.normal(1.0, 0.3, N), 0.3, 1.9)
    idio = np.exp(rng.normal(np.log(0.013), 0.3, N))  # 1.3% daily median
    # Ito correction: log-returns have mean -sigma^2/2 so every stock's *arithmetic* idiosyncratic return is
    # zero.  Without it high-vol stocks earn a spurious premium and any 'pick the winners' rule inherits it.
    eps = rng.standard_t(5, (T, N)) / np.sqrt(5 / 3) * idio - 0.5 * idio ** 2

    drift = np.zeros((T, N))
    if signal_strength > 0:
        rho = np.exp(-1 / 85.0)  # half-life ~ 59 trading days  (~ 3 months)
        sd = signal_strength / 252.0  # stationary sd of the daily drift (annualised sd = signal_strength)
        z = rng.standard_normal((T, N))
        drift[0] = sd * rng.standard_normal(N)
        for t in range(1, T):
            drift[t] = rho * drift[t - 1] + np.sqrt(1 - rho ** 2) * sd * z[t]
    r = beta * f[:, None] + eps + drift

    # delistings: each stock draws a delisting day from an exponential clock; low-cap names more likely
    shares = np.exp(rng.normal(0, 0.6, N)) * 1e8
    p0 = np.exp(rng.normal(np.log(400), 0.7, N))
    hazard = delist_rate / 252.0 * np.where(np.arange(N) >= int(0.4 * N), 2.0, 0.4)
    last = np.full(N, T - 1)
    for j in range(N):
        d = rng.geometric(hazard[j]) if hazard[j] > 0 else T + 1
        if d < T - 60 and d > 300:  # never in the first ~1.2 years, never in the last 60 days
            last[j] = d
            r[d, j] = np.log(1 - terminal_drop)  # the final-day loss
    # late listings: a third of the stocks list a bit later (so the universe changes)
    first = np.zeros(N, int)
    late = rng.choice(N, N // 3, replace=False)
    first[late] = rng.integers(1, T // 3, len(late))

    logc = np.log(p0) + np.cumsum(r, axis=0)
    close = np.exp(logc)
    prev = np.vstack([np.full((1, N), np.nan), close[:-1]])
    prev[0] = p0
    nu = 0.0
    gap_noise = 0.15 * idio * rng.standard_normal((T, N))
    gap = overnight_share * r + gap_noise
    open_ = prev * np.exp(gap)
    # dollar volume: lognormal around a size-dependent level, mean-reverting noise
    base = 2e8 * (shares * p0 / np.median(shares * p0)) ** 0.8
    turnover = base * np.exp(0.35 * rng.standard_normal((T, N)))

    t_idx = np.arange(T)[:, None]
    alive = (t_idx >= first) & (t_idx <= last)
    close = np.where(alive, close, np.nan)
    open_ = np.where(alive, open_, np.nan)
    turnover = np.where(alive, turnover, np.nan)

    # point-in-time index: top ``index_size`` by market cap among stocks alive, rebuilt each Jun/Dec
    cap = close * shares
    member = np.zeros((T, N), bool)
    cur = np.zeros(N, bool)
    months = dates.astype("datetime64[M]").astype(int) % 12
    ym = dates.astype("datetime64[M]").astype(int)
    seen = set()
    for t in range(T):
        reb = (months[t] in (5, 11) and ym[t] not in seen) or t == 0 or (np.isnan(cap[t][cur]).any())
        if reb:
            seen.add(ym[t])
            order = np.argsort(-np.nan_to_num(cap[t], nan=-1))
            order = [j for j in order if alive[t, j]]
            if np.isnan(cap[t][cur]).any() and t > 0:
                keep = [j for j in np.flatnonzero(cur) if alive[t, j]]
                fill = [j for j in order if j not in keep][: index_size - len(keep)]
                sel = keep + fill
            else:
                sel = order[:index_size]
            cur = np.zeros(N, bool); cur[sel] = True
        member[t] = cur
    symbols = [f"S{j:03d}" for j in range(N)]
    m = Market(dates, symbols, open_, close, turnover, member,
               meta={"synthetic": True, "seed": seed, "signal_strength": signal_strength,
                     "n_delisted": int(np.sum(last < T - 1)), "last_day": last})
    return m
