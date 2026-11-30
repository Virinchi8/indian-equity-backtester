#!/usr/bin/env python3
"""Turn a folder of downloaded bhavcopy files into prices.csv + a verification report.

    python scripts/build_real_dataset.py --bhav ~/nse_bhav --out data/real
    python scripts/build_real_dataset.py --bhav ~/nse_bhav --out data/real --symbols RELIANCE,TCS,INFY

Without --symbols: the point-in-time Nifty 50 universe (prices.csv).  With --symbols (or
--symbols-file, one ticker per line): a hand-picked universe (prices_custom.csv); see the survivorship
warning printed in the report.  READ THE REPORT before trusting any result.
"""
import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtester.bhavcopy import build_market, check_day, parse_text  # noqa: E402
from backtester.market import save_prices_csv  # noqa: E402

CUSTOM_WARNING = ("WARNING: custom universe.  A list of stocks picked today is picked with hindsight "
                  "(survivorship bias): results are optimistic.  Ticker changes are NOT stitched "
                  "(a renamed stock appears as two symbols).")


def read_days(bhav: Path) -> dict:
    """Parse every cached day, refusing any file that is not that day's genuine bhavcopy."""
    days, bad = {}, []
    for f in sorted(bhav.expanduser().glob("*.csv")):
        d = date.fromisoformat(f.stem)
        text = f.read_text(encoding="utf-8", errors="replace")
        why = check_day(d, text)
        if why:
            bad.append(f"{f.name}: {why}")
            continue
        days[d] = parse_text(text)
    if bad:
        raise SystemExit(f"{len(bad)} cached file(s) are not valid bhavcopies for their date, e.g.\n  "
                         + "\n  ".join(bad[:5]) + "\nRun run_irl.bat (or fetch_bhavcopy.py) again: it deletes and re-fetches them.")
    return days


def build(bhav: Path, out: Path, custom: list[str] | None = None, min_adj: float = 0.02) -> tuple[Path, str]:
    days = read_days(bhav)
    if not days:
        raise SystemExit("no .csv files found")
    m, adjs, cov = build_market(days, min_adj=min_adj, custom=custom)
    out.mkdir(parents=True, exist_ok=True)
    prices = out / ("prices_custom.csv" if custom else "prices.csv")
    save_prices_csv(m, str(prices))
    lines = [f"days loaded: {len(days)}  ({min(days)} .. {max(days)})", f"symbols with data: {m.N}",
             f"corporate-action adjustments (|PREV_CLOSE/close-1| > {min_adj:.0%}): {len(adjs)}"]
    if custom:
        lines.insert(0, CUSTOM_WARNING)
        nf = m.meta.get("not_found", [])
        lines.append(f"requested but never found in the data (typo, renamed or not on NSE EQ): {nf if nf else 'none'}")
        for j, s in enumerate(m.symbols):
            idx = m.listed[:, j].nonzero()[0]
            lines.append(f"  {s:12s} first {m.dates[idx[0]]}  last {m.dates[idx[-1]]}  days {len(idx)}")
    for x in adjs:
        lines.append(f"  adj {x.symbol:12s} {x.date} factor {x.factor:.4f}")
    if not custom:
        gaps = Counter(n for v in cov.values() for n in v)
        lines.append(f"days with at least one index member missing a price: {len(cov)}")
        for name, k in gaps.most_common():
            lines.append(f"  missing {name:45s} on {k} days")
    text = "\n".join(lines) + "\n"
    rep = out / ("report_custom.txt" if custom else "report.txt")
    rep.write_text(text)
    return prices, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bhav", required=True); ap.add_argument("--out", default="data/real")
    ap.add_argument("--min-adj", type=float, default=0.02)
    ap.add_argument("--symbols", help="comma-separated NSE tickers for a custom universe")
    ap.add_argument("--symbols-file", help="text file, one ticker per line (# comments allowed)")
    a = ap.parse_args()
    custom = None
    if a.symbols:
        custom = a.symbols.split(",")
    if a.symbols_file:
        custom = (custom or []) + [ln.split("#")[0].strip() for ln in Path(a.symbols_file).read_text().splitlines()]
    prices, text = build(Path(a.bhav), Path(a.out), custom, a.min_adj)
    print("\n".join(text.splitlines()[:6]))
    print(f"... full report next to {prices}")


if __name__ == "__main__":
    main()
