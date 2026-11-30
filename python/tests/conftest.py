import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtester.market import Market  # noqa: E402


def tiny_market(T=12, n=3, price=100.0, open_=None, close=None, turnover=1e9, member=None):
    dates = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + T)
    c = np.full((T, n), price) if close is None else np.array(close, float)
    o = c.copy() if open_ is None else np.array(open_, float)
    v = np.full((T, n), turnover)
    mem = np.ones((T, n), bool) if member is None else np.array(member, bool)
    return Market(dates, [f"A{i}" for i in range(n)], o, c, v, mem)


@pytest.fixture(scope="session")
def planted():
    from backtester.synthetic import make_market
    return [make_market(s, signal_strength=0.4) for s in range(6)]


@pytest.fixture(scope="session")
def null_world():
    from backtester.synthetic import make_market
    return [make_market(s, signal_strength=0.0) for s in range(6)]
