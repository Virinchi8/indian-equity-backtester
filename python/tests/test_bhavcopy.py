import io
from datetime import date

import numpy as np
import pytest

from backtester import bhavcopy as bc
from backtester.membership import Membership, load_symbols

HDR = {
    "legacy": "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,",
    "secfull": "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER",
    "udiff": "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd",
}


def line(layout, sym, o, c, prev, val, series="EQ", d="2020-01-01"):
    if layout == "legacy":
        return f"{sym},{series},{o},{max(o,c)},{min(o,c)},{c},{c},{prev},1000,{val},01-JAN-2020,10,INE000A01010,"
    if layout == "secfull":
        return f"{sym}, {series}, 01-Jan-2020, {prev}, {o}, {max(o,c)}, {min(o,c)}, {c}, {c}, {c}, 1000, {val/1e5}, 10, 500, 50.0"
    return f"{d},{d},CM,NSE,STK,1,INE000A01010,{sym},{series},,{o},{max(o,c)},{min(o,c)},{c},{c},{prev},1000,{val},10"


@pytest.mark.parametrize("layout", ["legacy", "secfull", "udiff"])
def test_each_layout_parses_to_the_same_values(layout):
    text = "\n".join([HDR[layout], line(layout, "TCS", 100.5, 102.25, 100.0, 5e8),
                      line(layout, "JUNKBE", 5, 5, 5, 1e5, series="BE"),
                      line(layout, "INFY", 50, 49, 50.5, 2.5e8)])
    d = bc.parse_text(text)
    assert set(d) == {"TCS", "INFY"}                      # non-EQ series dropped
    assert d["TCS"].open == 100.5 and d["TCS"].close == 102.25 and d["TCS"].prev == 100.0
    assert d["TCS"].value == pytest.approx(5e8)           # lakhs converted to rupees for secfull


def test_unknown_header_raises_and_shows_what_it_saw():
    with pytest.raises(bc.UnknownLayout) as e:
        bc.parse_text("A,B,C\n1,2,3\n")
    assert "A,B,C" in str(e.value)


def test_bad_rows_are_skipped_not_fatal():
    text = HDR["legacy"] + "\nX,EQ,-,1,1,-,1,1,1,1,d,1,i,\nY,EQ,10,11,9,10.5,10.5,10,1,100,d,1,i,\nshort\n"
    assert set(bc.parse_text(text)) == {"Y"}


def _fixture_days(split_on=None, split_factor=2.0, n=30):
    """Two index stocks for ~30 days; TCS does a 2:1 split on day ``split_on`` (price halves)."""
    rng = np.random.default_rng(0)
    days = {}
    px = {"TCS": 3000.0, "INFY": 1500.0}
    d0 = date(2024, 1, 1)
    for i in range(n):
        d = date.fromordinal(d0.toordinal() + i)
        if d.weekday() >= 5:
            continue
        rows = {}
        for s in px:
            prev_unadj = px[s]
            ret = rng.normal(0, 0.01)
            if s == "TCS" and split_on is not None and i == split_on:
                px[s] = px[s] / split_factor * (1 + ret)
                prev_reported = prev_unadj / split_factor       # exchange reports the adjusted previous close
            else:
                px[s] = px[s] * (1 + ret)
                prev_reported = prev_unadj
            rows[s] = bc.Row(s, px[s], px[s], prev_reported, 1e9)
        days[d] = rows
    return days


def test_split_is_neutralised_and_reported():
    days = _fixture_days(split_on=14)
    ds = sorted(days)
    mk, adjs, _ = bc.build_market(days, Membership(), load_symbols())
    j = mk.symbols.index("TCS")
    raw = np.array([days[d]["TCS"].close for d in ds])
    assert len(adjs) == 1 and adjs[0].symbol == "TCS" and adjs[0].factor == pytest.approx(0.5)
    # adjusted series has no jump; the last price is untouched, earlier ones are halved
    r = mk.close[1:, j] / mk.close[:-1, j] - 1
    assert np.abs(r).max() < 0.05
    assert mk.close[-1, j] == pytest.approx(raw[-1])
    assert mk.close[0, j] == pytest.approx(raw[0] * 0.5)
    k = mk.symbols.index("INFY")
    assert np.allclose(mk.close[:, k], [days[d]["INFY"].close for d in ds])       # untouched


def test_small_gaps_such_as_dividends_are_not_adjusted():
    days = _fixture_days()
    d = sorted(days)[10]
    days[d]["INFY"] = bc.Row("INFY", days[d]["INFY"].close, days[d]["INFY"].close, days[d]["INFY"].prev * 0.995, 1e9)
    _, adjs, _ = bc.build_market(days, Membership(), load_symbols())
    assert adjs == []


def test_coverage_report_flags_index_members_without_a_price():
    days = _fixture_days(n=10)
    _, _, cov = bc.build_market(days, Membership(), load_symbols())
    d = sorted(days)[0]
    assert d in cov and len(cov[d]) == 48               # only TCS and INFY have data, 48 other members missing
    assert not any("Tata Consultancy" in x for x in cov[d])


def test_membership_flag_follows_the_symbol_map_across_a_rename():
    # Zomato -> Eternal on 2025-04-01: same entity, different symbol, both must be flagged as members
    rows = lambda s: {s: bc.Row(s, 100, 100, 100, 1e9)}
    days = {date(2025, 3, 28): rows("ZOMATO"), date(2025, 4, 2): rows("ETERNAL")}
    mk, _, cov = bc.build_market(days, Membership(), load_symbols())
    assert mk.member[0, mk.symbols.index("ZOMATO")] and mk.member[1, mk.symbols.index("ETERNAL")]
