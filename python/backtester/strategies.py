"""Strategies.  Each factory returns ``f(view) -> weights`` and exposes ``f.params``.

All of them are long-only (delivery shorting is not available in India), choose from the
point-in-time index members that traded today, and use only ``view`` (rows 0..t)."""
from __future__ import annotations

import numpy as np

from .engine import View


def _top_k(score: np.ndarray, ok: np.ndarray, k: int, largest: bool = True) -> np.ndarray:
    w = np.zeros(len(score))
    idx = np.flatnonzero(ok & np.isfinite(score))
    if len(idx) == 0:
        return w
    order = idx[np.argsort(-score[idx] if largest else score[idx], kind="stable")][:k]
    w[order] = 1.0 / len(order)
    return w


def momentum(lookback: int = 252, skip: int = 21, k: int = 15):
    """12-1 style: return from t-lookback to t-skip, buy the top k, equal weight."""
    def f(v: View) -> np.ndarray:
        t = v.t
        if t < lookback:
            return np.zeros(v.close.shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            score = v.close[t - skip] / v.close[t - lookback] - 1.0
        return _top_k(score, v.investable, k, largest=True)
    f.params = dict(name="momentum", lookback=lookback, skip=skip, k=k)
    return f


def low_vol(window: int = 63, k: int = 15):
    def f(v: View) -> np.ndarray:
        t = v.t
        if t < window:
            return np.zeros(v.close.shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.diff(np.log(v.close[t - window: t + 1]), axis=0)
            sd = np.where(np.isfinite(r).sum(0) >= int(0.9 * window), np.nanstd(r, axis=0), np.nan)
        return _top_k(sd, v.investable, k, largest=False)
    f.params = dict(name="low_vol", window=window, k=k)
    return f


def reversal(window: int = 21, k: int = 15):
    """Short-term reversal: buy the k worst performers of the last ``window`` days."""
    def f(v: View) -> np.ndarray:
        t = v.t
        if t < window:
            return np.zeros(v.close.shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            score = v.close[t] / v.close[t - window] - 1.0
        return _top_k(score, v.investable, k, largest=False)
    f.params = dict(name="reversal", window=window, k=k)
    return f


def equal_weight():
    """The benchmark: every point-in-time member, equal weight, rebalanced monthly (costs included)."""
    def f(v: View) -> np.ndarray:
        w = v.investable.astype(float)
        return w / w.sum() if w.sum() else w
    f.params = dict(name="equal_weight")
    return f


GRIDS = {
    "momentum": [dict(lookback=L, skip=s, k=k) for L in (126, 189, 252) for s in (5, 21) for k in (10, 15, 20)],
    "low_vol": [dict(window=w, k=k) for w in (42, 63, 126) for k in (10, 15, 20)],
    "reversal": [dict(window=w, k=k) for w in (5, 10, 21) for k in (10, 15, 20)],
}
FACTORIES = {"momentum": momentum, "low_vol": low_vol, "reversal": reversal}
