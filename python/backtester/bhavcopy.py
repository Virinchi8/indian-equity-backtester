"""NSE daily bhavcopy -> point-in-time Market.

I could not reach NSE from the build sandbox, so the three file layouts below are written from
documentation and memory and have NOT been run against live files.  That is why parsing is by
*column name* with aliases, why an unknown header raises an error that prints the header it saw
(``fetch_bhavcopy.py --probe`` shows you one), and why the loader reports - per day - every index
member it could not find a price for.  If a layout differs, add an alias; do not guess.

Layouts handled (header sets, case-insensitive):
  legacy  cmDDMONYYYYbhav.csv        SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,...
  secfull sec_bhavdata_full_*.csv    SYMBOL,SERIES,DATE1,PREV_CLOSE,OPEN_PRICE,...,CLOSE_PRICE,...,TURNOVER_LACS,...
  udiff   BhavCopy_NSE_CM_*.csv      TckrSymb,SctySrs,OpnPric,ClsPric,PrvsClsgPric,TtlTrfVal,...  (from July 2024)

Corporate actions: price series are made continuous using the exchange's own adjusted previous
close.  On a day when ``PREV_CLOSE / yesterday's CLOSE`` differs from 1 by more than ``min_adj``
(default 2%), earlier prices are scaled by that ratio.  Smaller gaps (ordinary dividends) are
left alone, so returns are *price* returns.  Every adjustment is returned so you can read the list.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

from .market import Market
from .membership import Membership, load_symbols, symbol_on

LAYOUTS = {
    "legacy": dict(symbol="SYMBOL", series="SERIES", open="OPEN", close="CLOSE", prev="PREVCLOSE",
                   value="TOTTRDVAL", value_mult=1.0),
    "secfull": dict(symbol="SYMBOL", series="SERIES", open="OPEN_PRICE", close="CLOSE_PRICE",
                    prev="PREV_CLOSE", value="TURNOVER_LACS", value_mult=1e5),
    "udiff": dict(symbol="TckrSymb", series="SctySrs", open="OpnPric", close="ClsPric",
                  prev="PrvsClsgPric", value="TtlTrfVal", value_mult=1.0),
}


class UnknownLayout(ValueError):
    pass


def detect_layout(header: list[str]) -> str:
    h = {c.strip().upper() for c in header}
    for name, L in LAYOUTS.items():
        need = {L[k].upper() for k in ("symbol", "series", "open", "close", "prev", "value")}
        if need <= h:
            return name
    raise UnknownLayout("unrecognised bhavcopy header; saw: " + ",".join(c.strip() for c in header))


def _f(x: str) -> float | None:
    x = x.strip().replace(",", "")
    if x in ("", "-"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


_DATE_COLUMN = {"legacy": ("TIMESTAMP", "%d-%b-%Y"), "secfull": ("DATE1", "%d-%b-%Y"), "udiff": ("TRADDT", "%Y-%m-%d")}


def file_date(text: str) -> date:
    """The trading date INSIDE a bhavcopy file (first data row).  Raises UnknownLayout on a non-bhavcopy
    body (an XML/HTML error page, an empty file) and ValueError if the date cannot be read."""
    rd = csv.reader(io.StringIO(text))
    header = next(rd, None)
    if not header:
        raise UnknownLayout("empty file")
    layout = detect_layout(header)
    col, fmt = _DATE_COLUMN[layout]
    idx = {c.strip().upper(): i for i, c in enumerate(header)}
    if col not in idx:
        raise ValueError(f"{layout} file without a {col} column")
    for rec in rd:
        if len(rec) > idx[col] and rec[idx[col]].strip():
            return datetime.strptime(rec[idx[col]].strip().title(), fmt).date()
    raise ValueError("no data rows")


def check_day(d: date, text: str) -> str | None:
    """None if ``text`` is a genuine bhavcopy for trading day ``d``, otherwise the reason it is not.

    Two failures happened on real downloads: an XML error page cached as if it were prices, and the
    sec_bhavdata_full endpoint answering a market HOLIDAY with the previous trading day's file (so a
    day the market was shut looked like a repeat of the day before).  Both are caught here."""
    try:
        got = file_date(text)
    except UnknownLayout:
        return "not a bhavcopy file: " + text[:60].replace("\n", " ").strip()
    except ValueError as e:
        return str(e)
    return None if got == d else f"file holds {got}, not {d} (NSE served another day's data)"


@dataclass
class Row:
    symbol: str
    open: float
    close: float
    prev: float
    value: float


def parse_text(text: str, series: tuple[str, ...] = ("EQ",)) -> dict[str, Row]:
    """One day's file -> {symbol: Row}, equity series only."""
    rd = csv.reader(io.StringIO(text))
    header = next(rd)
    layout = LAYOUTS[detect_layout(header)]
    idx = {c.strip().upper(): i for i, c in enumerate(header)}
    g = {k: idx[layout[k].upper()] for k in ("symbol", "series", "open", "close", "prev", "value")}
    out: dict[str, Row] = {}
    for rec in rd:
        if len(rec) <= max(g.values()):
            continue
        if rec[g["series"]].strip() not in series:
            continue
        o, c, p, v = (_f(rec[g[k]]) for k in ("open", "close", "prev", "value"))
        if o is None or c is None or p is None or o <= 0 or c <= 0:
            continue
        out[rec[g["symbol"]].strip()] = Row(rec[g["symbol"]].strip(), o, c, p, (v or 0.0) * layout["value_mult"])
    return out


@dataclass
class Adjustment:
    symbol: str
    date: date
    factor: float


def build_market(days: dict[date, dict[str, Row]], membership: Membership | None = None,
                 symbols: dict | None = None, min_adj: float = 0.02,
                 custom: list[str] | None = None) -> tuple[Market, list[Adjustment], dict]:
    """Assemble adjusted arrays for every symbol that is ever an index member.

    ``custom``: a hand-picked list of NSE tickers instead of the index.  Then "member" simply means
    "has a price that day", there is no point-in-time membership, and ``meta['not_found']`` lists the
    requested tickers that never appear in the data.  A list chosen today is chosen with hindsight
    (survivorship bias): treat custom-universe results as optimistic.  A ticker change (e.g. ZOMATO ->
    ETERNAL) shows up as two separate symbols; history is not stitched together.

    Returns (market, adjustments, coverage) where ``coverage[date]`` lists index members whose
    symbol was missing from that day's file - the check on the symbol map."""
    ds = sorted(days)
    if custom:
        wanted = sorted({x.strip().upper() for x in custom if x.strip()})
        membership, symbols = None, {}
    else:
        membership = membership or Membership()
        symbols = symbols or load_symbols()
        wanted = sorted({s for ents in symbols.values() for (s, *_rest) in ents if s})
    # keep only symbols that were ever members under that symbol
    col = {s: j for j, s in enumerate(wanted)}
    T, N = len(ds), len(wanted)
    o = np.full((T, N), np.nan); c = np.full((T, N), np.nan); v = np.zeros((T, N))
    prev = np.full((T, N), np.nan)
    for i, d in enumerate(ds):
        for s, r in days[d].items():
            j = col.get(s)
            if j is not None:
                o[i, j], c[i, j], prev[i, j], v[i, j] = r.open, r.close, r.prev, r.value
    adjs: list[Adjustment] = []
    fac = np.ones((T, N))
    for j in range(N):
        # forward pass to find events, then backward cumulative product
        events = {}
        last_close = None
        for i in range(T):
            if not np.isfinite(c[i, j]):
                continue
            if last_close is not None and np.isfinite(prev[i, j]):
                f = prev[i, j] / last_close
                if abs(f - 1.0) > min_adj:
                    events[i] = f
                    adjs.append(Adjustment(wanted[j], ds[i], float(f)))
            last_close = c[i, j]
        cum = 1.0
        for i in range(T - 1, -1, -1):
            fac[i, j] = cum
            if i in events:
                cum *= events[i]
    ac, ao = c * fac, o * fac
    # point-in-time membership by symbol on each date
    mem = np.zeros((T, N), bool)
    coverage: dict[date, list[str]] = {}
    if custom:
        mem = np.isfinite(c) & np.isfinite(o)
    for i, d in enumerate(ds):
        missing = []
        for e in (membership.members(d) if membership else []):
            s = symbol_on(symbols, e, d)
            if s is None or s not in col:
                missing.append(e)
                continue
            j = col[s]
            if np.isfinite(c[i, j]):
                mem[i, j] = True
            else:
                missing.append(f"{e} ({s})")
        if missing:
            coverage[d] = sorted(missing)
    dates = np.array([np.datetime64(d.isoformat()) for d in ds], dtype="datetime64[D]")
    keep = np.isfinite(c).any(0)
    meta = {"synthetic": False, "min_adj": min_adj, "universe": "custom" if custom else "nifty50-pit"}
    if custom:
        meta["not_found"] = [s for s, k in zip(wanted, keep) if not k]
    mk = Market(dates, [s for s, k in zip(wanted, keep) if k], ao[:, keep], ac[:, keep], v[:, keep],
                mem[:, keep], meta=meta)
    return mk, adjs, coverage
