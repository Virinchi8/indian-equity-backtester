"""Performance statistics, with the uncertainty attached.

Annualisation uses 252 days.  ``rf`` is an annual risk-free rate; Sharpe is on excess returns.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

ND = NormalDist()
ANN = 252


def sharpe(r: np.ndarray, rf: float = 0.0) -> float:
    r = np.asarray(r, float)
    ex = r - ((1 + rf) ** (1 / ANN) - 1)
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * math.sqrt(ANN)) if sd > 1e-12 else float("nan")


def sortino(r: np.ndarray, rf: float = 0.0) -> float:
    r = np.asarray(r, float)
    ex = r - ((1 + rf) ** (1 / ANN) - 1)
    dd = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    return float(ex.mean() / dd * math.sqrt(ANN)) if dd > 0 else float("nan")


def equity_curve(r: np.ndarray, start: float = 1.0) -> np.ndarray:
    return start * np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(r, float))])


def drawdown(equity: np.ndarray) -> np.ndarray:
    e = np.asarray(equity, float)
    return e / np.maximum.accumulate(e) - 1.0


def max_drawdown(equity: np.ndarray) -> float:
    return float(drawdown(equity).min())


def cagr(equity: np.ndarray) -> float:
    n = len(equity) - 1
    return float((equity[-1] / equity[0]) ** (ANN / n) - 1) if n > 0 and equity[0] > 0 else float("nan")


def alpha_beta(r: np.ndarray, bench: np.ndarray, rf: float = 0.0) -> tuple[float, float, float]:
    """OLS of excess strategy return on excess benchmark return.  Returns (annual alpha, beta, alpha t-stat)."""
    r, b = np.asarray(r, float), np.asarray(bench, float)
    d = (1 + rf) ** (1 / ANN) - 1
    y, x = r - d, b - d
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    s2 = res @ res / (len(y) - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[0] * ANN), float(coef[1]), float(coef[0] / math.sqrt(cov[0, 0]))


def appraisal_returns(r: np.ndarray, bench: np.ndarray) -> np.ndarray:
    """Return left after removing the benchmark exposure: r - beta*bench (beta by OLS on the sample).
    Its Sharpe is the appraisal ratio: skill measured net of market beta and of any beta tilt."""
    r, b = np.asarray(r, float), np.asarray(bench, float)
    beta = np.cov(r, b, ddof=1)[0, 1] / np.var(b, ddof=1)
    return r - beta * b


def skew_kurt(r: np.ndarray) -> tuple[float, float]:
    r = np.asarray(r, float)
    z = (r - r.mean()) / r.std()
    return float(np.mean(z ** 3)), float(np.mean(z ** 4))  # kurtosis, not excess


def block_bootstrap_sharpe(r: np.ndarray, rf: float = 0.0, block: int = 21, n_boot: int = 2000,
                           seed: int = 0, level: float = 0.95) -> tuple[float, float, np.ndarray]:
    """Circular block bootstrap CI for the Sharpe ratio (keeps volatility clustering)."""
    r = np.asarray(r, float)
    n = len(r)
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / block)
    starts = rng.integers(0, n, (n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    samples = r[idx.reshape(n_boot, -1)[:, :n]]
    d = (1 + rf) ** (1 / ANN) - 1
    ex = samples - d
    sh = ex.mean(1) / ex.std(1, ddof=1) * math.sqrt(ANN)
    a = (1 - level) / 2
    return float(np.quantile(sh, a)), float(np.quantile(sh, 1 - a)), sh


def prob_sharpe_gt(r: np.ndarray, benchmark_sr_annual: float = 0.0, rf: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012): P(true SR > benchmark)."""
    r = np.asarray(r, float)
    n = len(r)
    d = (1 + rf) ** (1 / ANN) - 1
    ex = r - d
    sr = ex.mean() / ex.std(ddof=1)
    g3, g4 = skew_kurt(ex)
    sr0 = benchmark_sr_annual / math.sqrt(ANN)
    denom = math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return ND.cdf((sr - sr0) * math.sqrt(n - 1) / denom)


def deflated_sharpe(r: np.ndarray, trial_sharpes_annual: np.ndarray, rf: float = 0.0) -> tuple[float, float]:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014).

    ``trial_sharpes_annual``: annualised Sharpe of *every* configuration tried to find ``r``.
    Returns (DSR = P(true SR > SR0), SR0 annualised) where SR0 is the Sharpe the best of
    N skill-less trials would be expected to show."""
    ts = np.asarray(trial_sharpes_annual, float)
    N = len(ts)
    if N < 2:
        return prob_sharpe_gt(r, 0.0, rf), 0.0
    v = ts.var(ddof=1) / ANN  # variance of per-day Sharpe estimates
    gam = 0.5772156649015329
    sr0 = math.sqrt(v) * ((1 - gam) * ND.inv_cdf(1 - 1 / N) + gam * ND.inv_cdf(1 - 1 / (N * math.e)))
    sr0_ann = sr0 * math.sqrt(ANN)
    return prob_sharpe_gt(r, sr0_ann, rf), sr0_ann


def summary(equity: np.ndarray, traded: np.ndarray | None = None, costs: float | None = None,
            rf: float = 0.0, bench_returns: np.ndarray | None = None) -> dict:
    eq = np.asarray(equity, float)
    r = eq[1:] / eq[:-1] - 1
    years = len(r) / ANN
    out = dict(
        cagr=cagr(eq), vol=float(r.std(ddof=1) * math.sqrt(ANN)), sharpe=sharpe(r, rf), sortino=sortino(r, rf),
        max_dd=max_drawdown(eq), final=float(eq[-1] / eq[0]), years=years,
    )
    out["calmar"] = out["cagr"] / abs(out["max_dd"]) if out["max_dd"] < 0 else float("nan")
    if traded is not None:
        out["turnover_pa"] = float(np.sum(traded) / 2 / np.mean(eq) / years)  # one-way, x of capital
    if costs is not None:
        out["cost_drag_pa"] = float(costs / np.mean(eq) / years)
    if bench_returns is not None and len(bench_returns) == len(r):
        a, b, t = alpha_beta(r, bench_returns, rf)
        out.update(alpha=a, beta=b, alpha_t=t)
    return out
