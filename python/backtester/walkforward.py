"""Walk-forward evaluation: pick parameters on the past, trade them on the future, stitch.

For every fold the configuration with the best *net* in-sample Sharpe is chosen using returns up to
the fold boundary only, then traded out-of-sample with the *actual* portfolio carried over, so the
cost of switching parameters is paid.  The result is compared with the hindsight-optimal single
configuration (what a naive backtest reports) so the gap - the overfitting - is visible."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import engine, metrics
from .costs import CostModel
from .market import Market


@dataclass
class Fold:
    train: tuple[int, int]
    test: tuple[int, int]
    chosen: dict
    is_sharpe: float
    oos_sharpe: float
    oos_return: float


@dataclass
class WFResult:
    family: str
    folds: list[Fold]
    oos_equity: np.ndarray            # stitched, starts at capital, aligned to oos_dates
    oos_dates: np.ndarray
    oos_traded: np.ndarray
    oos_costs: float
    grid_sharpes: np.ndarray          # full-sample net Sharpe of every config (the "trials")
    hindsight_best: dict
    hindsight_sharpe: float
    hindsight_range: tuple[int, int]
    configs: list = field(default_factory=list)
    grid_ir: np.ndarray | None = None          # appraisal ratio (Sharpe of beta-hedged returns) of every config
    ir_best: dict | None = None
    ir_best_value: float | None = None
    ir_best_returns: np.ndarray | None = None  # beta-hedged returns of that config (for the deflated Sharpe)


def walk_forward(m: Market, family: str, factory, grid: list[dict], *, costs: CostModel | None = None,
                 capital: float = 1e7, rf: float = 0.0, cash_rate: float = 0.0, warmup: int = 300,
                 train: int = 756, test: int = 252, step: int | None = None,
                 bench_returns: np.ndarray | None = None) -> WFResult:
    costs = costs or CostModel()
    step = step or test
    full = [engine.run(m, factory(**g), costs=costs, capital=capital, cash_rate=cash_rate) for g in grid]
    folds_idx = []
    s = warmup + train
    while s + 1 < m.T:
        folds_idx.append((s, min(s + test, m.T)))
        s += step
    folds: list[Fold] = []
    state = None
    eq_parts, traded_parts, cost_total = [], [], 0.0
    for j, (a, b) in enumerate(folds_idx):
        tr = (a - train, a)
        sh = np.array([metrics.sharpe(r.equity[tr[0] + 1: tr[1]] / r.equity[tr[0]: tr[1] - 1] - 1, rf) for r in full])
        best = int(np.nanargmax(sh))
        strat = factory(**grid[best])
        seg_start = a if j == 0 else a - 1          # carry the portfolio across the boundary
        res = engine.run(m, strat, costs=costs, capital=capital, cash_rate=cash_rate,
                         start=seg_start, end=b, state=state)
        state = res.state
        state = engine.State(state.cash, state.shares, None)
        part = res.equity if j == 0 else res.equity[1:]
        eq_parts.append(part)
        traded_parts.append(res.traded if j == 0 else res.traded[1:])
        cost_total += res.total_costs
        oos_r = res.equity[1:] / res.equity[:-1] - 1
        folds.append(Fold(tr, (a, b), grid[best], float(sh[best]), metrics.sharpe(oos_r, rf),
                          float(res.equity[-1] / res.equity[0] - 1)))
        # rescale so the next fold continues from the same equity (state already holds the actual shares)
    eq = np.concatenate(eq_parts)
    dates = m.dates[folds_idx[0][0]: folds_idx[-1][1]]
    full_sh = np.array([metrics.sharpe(r.returns[warmup:], rf) for r in full])
    hb = int(np.nanargmax(full_sh))
    out = WFResult(family, folds, eq, dates, np.concatenate(traded_parts), cost_total, full_sh,
                   grid[hb], float(full_sh[hb]), (warmup, m.T), configs=grid)
    if bench_returns is not None:
        act = [metrics.appraisal_returns(r.returns[warmup:], bench_returns[warmup:]) for r in full]
        ir = np.array([metrics.sharpe(a, 0.0) for a in act])
        ib = int(np.nanargmax(ir))
        out.grid_ir, out.ir_best, out.ir_best_value, out.ir_best_returns = ir, grid[ib], float(ir[ib]), act[ib]
    return out
