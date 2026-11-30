#!/usr/bin/env python3
"""One command to bring the data up to date, with no dates to edit.

    python scripts/update_data.py                       # Nifty 50 point-in-time universe
    python scripts/update_data.py --symbols RELIANCE,TCS --out result   # also (re)build a custom universe

It downloads every missing trading day up to the last completed weekday (cached days are skipped),
rebuilds prices.csv + report.txt, and prints a warning if the index-membership list is out of date.
"""
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_real_dataset as brd  # noqa: E402
import fetch_bhavcopy as fb  # noqa: E402
from backtester.membership import load_changes  # noqa: E402

MAX_MEMBERSHIP_AGE_DAYS = 200      # NSE reconstitutes the Nifty 50 about every six months


def last_completed_weekday(today: date) -> date:
    d = today - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def staleness_warnings(data_end: date, today: date, changes_path: Path | None = None,
                       max_age: int = MAX_MEMBERSHIP_AGE_DAYS) -> list[str]:
    out = []
    last_change = max(c.effective for c in load_changes(changes_path))
    age = (data_end - last_change).days
    if age > max_age:
        out.append(f"MEMBERSHIP LIST MAY BE STALE: the newest Nifty 50 change on file is {last_change}, "
                   f"{age} days before the end of the data ({data_end}).  NSE reconstitutes the index about "
                   "every March and September.  Add any newer changes to data/nifty50_changes_raw.csv and "
                   "data/nifty50_current.csv, or the Nifty-50 results after that date use an outdated index. "
                   "(Custom-universe runs are not affected.)")
    if (today - data_end).days > 7:
        out.append(f"Data ends {data_end}, {(today - data_end).days} days ago: the download did not reach today.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2012-01-02")
    ap.add_argument("--bhav", default="nse_bhav"); ap.add_argument("--out", default="result")
    ap.add_argument("--symbols"); ap.add_argument("--symbols-file")
    ap.add_argument("--today", help="override today's date (testing)")
    a = ap.parse_args()
    today = date.fromisoformat(a.today) if a.today else date.today()
    end = last_completed_weekday(today)
    bhav, out = Path(a.bhav), Path(a.out)
    print(f"Updating {bhav} from {a.start} to {end} ...")
    try:
        fb.download(date.fromisoformat(a.start), end, bhav, recheck_after=end - timedelta(days=7))
    except fb.Blocked as e:
        sys.exit(f"STOPPED: {e}\nNothing was cached for that day. Wait a few minutes and run again.")
    prices, text = brd.build(bhav, out)
    print(text.splitlines()[0]); print(f"wrote {prices}")
    custom = None
    if a.symbols:
        custom = a.symbols.split(",")
    if a.symbols_file:
        custom = (custom or []) + [ln.split("#")[0].strip() for ln in Path(a.symbols_file).read_text().splitlines()]
    if custom:
        p2, t2 = brd.build(bhav, out, custom)
        print(t2.splitlines()[0]); print(f"wrote {p2}")
    data_end = max(brd.read_days(bhav))
    for w in staleness_warnings(data_end, today):
        print("\n" + w)


if __name__ == "__main__":
    main()
