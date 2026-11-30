"""Tests for the update / custom-universe / quick-backtest tooling."""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fetch_bhavcopy as fb  # noqa: E402
import quick_backtest as qb  # noqa: E402
import update_data as ud  # noqa: E402
from backtester import bhavcopy as bc  # noqa: E402
from backtester import strategies as S  # noqa: E402
from backtester.synthetic import make_market  # noqa: E402


def _days(n=40, syms=("AAA", "BBB", "CCC")):
    out, d, px = {}, date(2020, 1, 1), {s: 100.0 for s in syms}
    while len(out) < n:
        if d.weekday() < 5:
            rows = {}
            for s in syms:
                c = px[s] * 1.001
                rows[s] = bc.Row(s, px[s], c, px[s], 1e8)
                px[s] = c
            out[d] = rows
        d += timedelta(days=1)
    return out


# ---------------------------------------------------------------- custom universe
def test_custom_universe_members_are_whatever_has_a_price_and_missing_tickers_are_reported():
    days = _days()
    m, adjs, cov = bc.build_market(days, custom=["aaa", " BBB ", "NOSUCH"])
    assert m.symbols == ["AAA", "BBB"]                 # case/space normalised, CCC and NOSUCH excluded
    assert m.meta["universe"] == "custom" and m.meta["not_found"] == ["NOSUCH"]
    assert m.member.all() and cov == {}


def test_custom_universe_does_not_use_the_index_files():
    days = _days()
    m, _, _ = bc.build_market(days, custom=["AAA"])
    assert m.N == 1 and bool(m.member.all())           # TCS-style index logic never consulted


def test_default_universe_is_still_the_point_in_time_index():
    days = _days()
    m, _, cov = bc.build_market(days)
    assert m.meta["universe"] == "nifty50-pit"


# ---------------------------------------------------------------- fetcher: holidays vs blocked
def _stub(monkeypatch, responses):
    """responses: url-suffix -> bytes | None | 'blocked'."""
    monkeypatch.setattr(fb, "candidates", lambda d: [("x", "u/" + d.isoformat())])
    monkeypatch.setattr(fb.time, "sleep", lambda s: None)

    def fake_fetch(url, **kw):
        r = responses.get(url.split("/")[-1])   # unlisted days: clean 404
        if r == "blocked":
            raise fb.Blocked(url)
        return r
    monkeypatch.setattr(fb, "fetch", fake_fetch)


def test_404_is_a_holiday_but_blocked_is_never_cached(monkeypatch, tmp_path):
    _stub(monkeypatch, {"2024-03-04": None, "2024-03-05": "blocked"})
    assert fb.get_day(date(2024, 3, 4), tmp_path) == "none"
    assert (tmp_path / "2024-03-04.holiday").exists()
    with pytest.raises(fb.Blocked):
        fb.get_day(date(2024, 3, 5), tmp_path)
    assert not (tmp_path / "2024-03-05.holiday").exists() and not (tmp_path / "2024-03-05.csv").exists()


def test_download_rechecks_recent_holiday_markers_and_skips_old_ones(monkeypatch, tmp_path):
    (tmp_path / "2024-03-04.holiday").write_text("")      # old marker: stays
    (tmp_path / "2024-03-11.holiday").write_text("")      # recent marker: file may not have been published yet
    _stub(monkeypatch, {"2024-03-11": b"SYMBOL,SERIES\nA,EQ\n", "2024-03-12": None})
    n = fb.download(date(2024, 3, 4), date(2024, 3, 12), tmp_path, recheck_after=date(2024, 3, 8), log=lambda *_: None)
    assert n == 7                                         # 7 weekdays visited
    assert (tmp_path / "2024-03-04.holiday").exists()
    assert (tmp_path / "2024-03-11.csv").exists() and not (tmp_path / "2024-03-11.holiday").exists()
    assert (tmp_path / "2024-03-12.holiday").exists()


def test_fetch_raises_blocked_on_403_after_retries(monkeypatch):
    import urllib.error
    calls = []

    def boom(req, timeout=0):
        calls.append(1)
        raise urllib.error.HTTPError("u", 403, "forbidden", {}, None)
    monkeypatch.setattr(fb.urllib.request, "urlopen", boom)
    monkeypatch.setattr(fb.time, "sleep", lambda s: None)
    with pytest.raises(fb.Blocked):
        fb.fetch("http://x/y", tries=3)
    assert len(calls) == 3


# ---------------------------------------------------------------- update_data
def test_last_completed_weekday():
    assert ud.last_completed_weekday(date(2026, 12, 1)) == date(2026, 11, 30)   # Tue -> Mon
    assert ud.last_completed_weekday(date(2026, 11, 30)) == date(2026, 11, 27)  # Mon -> Fri
    assert ud.last_completed_weekday(date(2026, 11, 29)) == date(2026, 11, 27)  # Sun -> Fri


def test_membership_staleness_warning_fires_only_when_old():
    fresh = ud.staleness_warnings(date(2025, 12, 31), date(2025, 12, 31))
    assert fresh == []                                         # newest change on file is 2025-09-30
    stale = ud.staleness_warnings(date(2026, 11, 27), date(2026, 11, 30))
    assert len(stale) == 1 and "STALE" in stale[0] and "2025-09-30" in stale[0]
    behind = ud.staleness_warnings(date(2025, 12, 31), date(2026, 11, 30))
    assert any("did not reach today" in w for w in behind)


# ---------------------------------------------------------------- quick_backtest
def test_quick_backtest_runs_and_rejects_short_history():
    m = make_market(1, n_stocks=12, n_days=900, signal_strength=0.0)
    rows, res = qb.report(m, S.momentum(252, 21, 3), 0.06)
    assert set(rows) == {"strategy", "equal-weight"}
    assert "alpha" in rows["strategy"] and "alpha" not in rows["equal-weight"]
    assert rows["strategy"]["lo"] < rows["strategy"]["sharpe"] < rows["strategy"]["hi"]
    short = make_market(1, n_stocks=12, n_days=500)
    with pytest.raises(SystemExit):
        qb.report(short, S.momentum(252, 21, 3), 0.06)


def test_quick_backtest_benchmark_matches_the_verified_path():
    """Same numbers as make_results.stats_block for the same market (guards against slicing drift)."""
    sys.path.insert(0, str(SCRIPTS))
    import make_results as mr
    from backtester import engine
    m = make_market(2, n_stocks=20, n_days=1200, signal_strength=0.0)
    rows, res = qb.report(m, S.momentum(252, 21, 5), 0.06)
    bench = engine.run(m, S.equal_weight(), cash_rate=0.06)
    ref = mr.stats_block(res, bench.returns, 0.06)
    assert rows["strategy"]["sharpe"] == pytest.approx(ref["sharpe"], abs=1e-3)
    assert rows["strategy"]["cagr"] == pytest.approx(ref["cagr"], abs=1e-3)
