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

def _legacy(d):
    return (f"SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
            f"AAA,EQ,10,11,9,10.5,10.5,10,100,1050,{d.day:02d}-{d.strftime('%b').upper()}-{d.year},5,INE000000001,\n").encode()


def _secfull(d):
    return (f"SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
            f"AAA, EQ, {d.day:02d}-{d.strftime('%b')}-{d.year}, 10.00, 10.00, 11.00, 9.00, 10.50, 10.50, 10.2, 100, 0.01, 5, 50, 50.0\n").encode()


def _udiff(d):
    return (f"TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,OpnPric,ClsPric,PrvsClsgPric,TtlTrfVal\n"
            f"{d.isoformat()},{d.isoformat()},CM,NSE,STK,1,INE000000001,AAA,EQ,10,10.5,10,1050\n").encode()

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
    _stub(monkeypatch, {"2024-03-11": _legacy(date(2024, 3, 11)), "2024-03-12": None})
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


# ---------------------------------------------------------------- real-world failures: stale holiday file, XML error page
def test_check_day_accepts_each_layout_and_rejects_a_different_day():
    d = date(2025, 12, 24)
    for make in (_legacy, _secfull, _udiff):
        assert fb.check_day(d, make(d).decode()) is None
        assert "not %s" % date(2025, 12, 25) in fb.check_day(date(2025, 12, 25), make(d).decode())


def test_check_day_rejects_an_xml_error_page_and_empty_body():
    xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Error><Code>AccessDenied</Code></Error>'
    assert "not a bhavcopy" in fb.check_day(date(2024, 3, 5), xml)
    assert fb.check_day(date(2024, 3, 5), "") is not None


def test_holiday_answered_with_the_previous_days_file_is_recorded_as_a_holiday(monkeypatch, tmp_path):
    xmas, eve = date(2025, 12, 25), date(2025, 12, 24)
    monkeypatch.setattr(fb, "candidates", lambda d: [("secfull", "u/a"), ("legacy", "u/b")])
    monkeypatch.setattr(fb.time, "sleep", lambda s: None)
    monkeypatch.setattr(fb, "fetch", lambda url, **kw: _secfull(eve) if url == "u/a" else None)
    assert fb.get_day(xmas, tmp_path, log=lambda *_: None) == "none"
    assert (tmp_path / "2025-12-25.holiday").exists() and not (tmp_path / "2025-12-25.csv").exists()


def test_xml_error_page_is_blocked_not_cached_and_not_a_holiday(monkeypatch, tmp_path):
    monkeypatch.setattr(fb, "candidates", lambda d: [("x", "u/a")])
    monkeypatch.setattr(fb.time, "sleep", lambda s: None)
    monkeypatch.setattr(fb, "fetch", lambda url, **kw: b'<?xml version="1.0"?><Error/>')
    with pytest.raises(fb.Blocked):
        fb.get_day(date(2024, 3, 5), tmp_path, log=lambda *_: None)
    assert list(tmp_path.iterdir()) == []


def test_bad_cached_files_are_deleted_and_fetched_again(monkeypatch, tmp_path):
    d = date(2024, 3, 5)
    (tmp_path / "2024-03-05.csv").write_text('<?xml version="1.0"?><Error/>')      # earlier run cached an error page
    (tmp_path / "2024-03-06.csv").write_text(_legacy(date(2024, 3, 5)).decode())   # right layout, wrong day
    (tmp_path / "2024-03-07.csv").write_text(_legacy(date(2024, 3, 7)).decode())   # fine: must not be refetched
    monkeypatch.setattr(fb, "candidates", lambda dd: [("legacy", "u/" + dd.isoformat())])
    monkeypatch.setattr(fb.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(fb, "fetch", lambda url, **kw: calls.append(url) or (_legacy(date.fromisoformat(url[2:])) if url[2:] != "2024-03-06" else None))
    assert fb.get_day(d, tmp_path, log=lambda *_: None) == "legacy"
    assert fb.get_day(date(2024, 3, 6), tmp_path, log=lambda *_: None) == "none"   # 03-06 real holiday: stale file dropped
    assert fb.get_day(date(2024, 3, 7), tmp_path, log=lambda *_: None) == "cached"
    assert calls == ["u/2024-03-05", "u/2024-03-06"]
    assert fb.check_day(d, (tmp_path / "2024-03-05.csv").read_text()) is None


def test_build_refuses_unchecked_files_and_names_them(tmp_path):
    import build_real_dataset as brd
    (tmp_path / "2024-03-05.csv").write_text(_legacy(date(2024, 3, 5)).decode())
    (tmp_path / "2024-03-06.csv").write_text('<?xml version="1.0"?>')
    with pytest.raises(SystemExit) as e:
        brd.read_days(tmp_path)
    assert "2024-03-06.csv" in str(e.value) and "not a bhavcopy" in str(e.value)
