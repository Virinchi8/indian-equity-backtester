"""Market container + CSV loader.  Prices are split/bonus-adjusted; ``turnover`` is rupees traded."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Market:
    dates: np.ndarray            # (T,) datetime64[D]
    symbols: list[str]           # (N,)
    open: np.ndarray             # (T,N) adjusted open, NaN where not trading
    close: np.ndarray            # (T,N) adjusted close, NaN where not trading
    turnover: np.ndarray         # (T,N) rupee value traded, NaN/0 where not trading
    member: np.ndarray           # (T,N) bool, point-in-time index membership *as of that date*
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        T, N = self.close.shape
        assert self.open.shape == (T, N) and self.turnover.shape == (T, N) and self.member.shape == (T, N)
        assert len(self.dates) == T and len(self.symbols) == N
        assert np.all(np.diff(self.dates.astype("int64")) > 0), "dates must be strictly increasing"
        self.listed = np.isfinite(self.close) & np.isfinite(self.open)

    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.symbols)

    def slice(self, a: int, b: int) -> "Market":
        return Market(self.dates[a:b], self.symbols, self.open[a:b], self.close[a:b],
                      self.turnover[a:b], self.member[a:b], dict(self.meta))

    def survivors_only(self) -> "Market":
        """The classic mistake: keep only stocks still trading on the last date."""
        keep = self.listed[-1]
        return Market(self.dates, [s for s, k in zip(self.symbols, keep) if k], self.open[:, keep],
                      self.close[:, keep], self.turnover[:, keep], self.member[:, keep], dict(self.meta))


def save_prices_csv(m: Market, path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["date", "symbol", "open", "close", "turnover", "member"])
        for t in range(m.T):
            for j in range(m.N):
                if m.listed[t, j]:
                    w.writerow([str(m.dates[t]), m.symbols[j], repr(float(m.open[t, j])),
                                repr(float(m.close[t, j])), repr(float(m.turnover[t, j])),
                                int(m.member[t, j])])


def load_prices_csv(path: str) -> Market:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    dates = np.array(sorted({r["date"] for r in rows}), dtype="datetime64[D]")
    symbols = sorted({r["symbol"] for r in rows})
    di = {str(d): i for i, d in enumerate(dates)}
    si = {s: j for j, s in enumerate(symbols)}
    T, N = len(dates), len(symbols)
    o = np.full((T, N), np.nan); c = np.full((T, N), np.nan)
    v = np.zeros((T, N)); mem = np.zeros((T, N), bool)
    for r in rows:
        i, j = di[r["date"]], si[r["symbol"]]
        o[i, j] = float(r["open"]); c[i, j] = float(r["close"])
        v[i, j] = float(r["turnover"]); mem[i, j] = r["member"] == "1"
    return Market(dates, symbols, o, c, v, mem)
