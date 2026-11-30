#!/usr/bin/env python3
"""Backtest one strategy on a price file (real or custom universe) with Indian delivery costs.

    python scripts/quick_backtest.py --prices result/prices_custom.csv --strategy momentum --k 3
    python scripts/quick_backtest.py --prices result/prices.csv --strategy low_vol --window 63 --k 15 --start 2016-01-01

Prints the strategy next to an equal-weight benchmark of the same universe: CAGR, Sharpe with a
bootstrap interval, max drawdown, alpha/beta, turnover and the cost drag.  One configuration = no
selection bias; if you try many, remember the best of N looks better than it is.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtester import engine, metrics as M, strategies as S  # noqa: E402
from backtester.market import load_prices_csv  # noqa: E402

WARM = 300


def build_strategy(name, a):
    if name == "momentum":
        return S.momentum(a.lookback, a.skip, a.k)
    if name == "low_vol":
        return S.low_vol(a.window, a.k)
    if name == "reversal":
        return S.reversal(a.window, a.k)
    if name == "equal_weight":
        return S.equal_weight()
    raise SystemExit(f"unknown strategy {name}")


def stats(res, bench_ret, rf, first, with_bench):
    """Same slicing as make_results.stats_block (the verified path)."""
    eq = res.equity[first:]
    r = eq[1:] / eq[:-1] - 1
    cost = float(sum(v[first:].sum() for v in res.fees.values()) + res.slippage[first:].sum())
    s = M.summary(eq, res.traded[first:], cost, rf, bench_ret[first:first + len(r)] if with_bench else None)
    s["lo"], s["hi"], _ = M.block_bootstrap_sharpe(r, rf, seed=1)
    return s


def report(m, strat, rf, start=None):
    first = WARM
    if start:
        first = max(WARM, int(np.searchsorted(m.dates, np.datetime64(start))))
    if m.T - first < 300:
        raise SystemExit(f"not enough history after warm-up: {m.T - first} days (need ~300+)")
    res = engine.run(m, strat, cash_rate=rf)
    ben = engine.run(m, S.equal_weight(), cash_rate=rf)
    return {"strategy": stats(res, ben.returns, rf, first, True),
            "equal-weight": stats(ben, ben.returns, rf, first, False)}, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", required=True)
    ap.add_argument("--strategy", default="momentum", choices=["momentum", "low_vol", "reversal", "equal_weight"])
    ap.add_argument("--lookback", type=int, default=252); ap.add_argument("--skip", type=int, default=21)
    ap.add_argument("--window", type=int, default=63); ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--start", help="YYYY-MM-DD, trade from this date (history before it is still used)")
    ap.add_argument("--rf", type=float, default=0.06)
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    m = load_prices_csv(a.prices)
    k = a.k
    if m.N < 2 * k:
        print(f"note: only {m.N} symbols, so k={k} is more than half the universe; the 'strategy' will be close to the benchmark")
    if m.N < 10 or "custom" in Path(a.prices).name:
        print("WARNING: hand-picked universe, chosen with hindsight: results are optimistic (survivorship bias).")
    rows, _ = report(m, build_strategy(a.strategy, a), a.rf, a.start)
    print(f"\n{m.N} symbols, {m.dates[0]} .. {m.dates[-1]}, costs = Indian delivery schedule, rf {a.rf:.0%}\n")
    print(f"{'':14s}{'CAGR':>8s}{'Sharpe':>8s}{'  95% CI':>16s}{'MaxDD':>8s}{'Turn/yr':>9s}{'Cost/yr':>9s}")
    for name, s in rows.items():
        print(f"{name:14s}{s['cagr']:8.1%}{s['sharpe']:8.2f}{'  [%5.2f,%5.2f]' % (s['lo'], s['hi']):>16s}"
              f"{s['max_dd']:8.1%}{s.get('turnover_pa', float('nan')):9.1f}{s.get('cost_drag_pa', float('nan')):9.2%}")
    s = rows["strategy"]
    if "alpha" in s:
        print(f"\nalpha vs equal-weight: {s['alpha']:+.1%}/yr (t = {s['alpha_t']:.2f}), beta {s['beta']:.2f}")
    print("\nA backtest is a record of the past, not a forecast, and not financial advice.")


if __name__ == "__main__":
    main()
