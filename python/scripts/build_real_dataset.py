#!/usr/bin/env python3
"""Turn a folder of downloaded bhavcopy files into data/real/prices.csv + a verification report.

    python scripts/build_real_dataset.py --bhav ~/nse_bhav --out data/real

Prints (and writes ``report.txt``): days loaded, every corporate-action adjustment found, and every
day on which an index member had no price - the check on the symbol map.  READ THE REPORT before
trusting any result.
"""
import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtester.bhavcopy import build_market, parse_text  # noqa: E402
from backtester.market import save_prices_csv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bhav", required=True); ap.add_argument("--out", default="data/real")
    ap.add_argument("--min-adj", type=float, default=0.02)
    a = ap.parse_args()
    files = sorted(Path(a.bhav).expanduser().glob("*.csv"))
    days = {}
    for f in files:
        days[date.fromisoformat(f.stem)] = parse_text(f.read_text(encoding="utf-8"))
    if not days:
        sys.exit("no .csv files found")
    m, adjs, cov = build_market(days, min_adj=a.min_adj)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    save_prices_csv(m, str(out / "prices.csv"))
    lines = [f"days loaded: {len(days)}  ({min(days)} .. {max(days)})", f"symbols with data: {m.N}",
             f"corporate-action adjustments (|PREV_CLOSE/close-1| > {a.min_adj:.0%}): {len(adjs)}"]
    for x in adjs:
        lines.append(f"  adj {x.symbol:12s} {x.date} factor {x.factor:.4f}")
    gaps = Counter(n for v in cov.values() for n in v)
    lines.append(f"days with at least one index member missing a price: {len(cov)}")
    for name, k in gaps.most_common():
        lines.append(f"  missing {name:45s} on {k} days")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:3 + 0]))
    print(f"... full report: {out/'report.txt'}  (prices: {out/'prices.csv'})")


if __name__ == "__main__":
    main()
