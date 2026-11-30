#!/usr/bin/env python3
"""Download NSE daily equity bhavcopy files to a local folder (run this on YOUR computer).

    python scripts/fetch_bhavcopy.py --probe 2024-03-05            # download one day, print its header
    python scripts/fetch_bhavcopy.py --start 2012-01-02 --end 2025-12-31 --out ~/nse_bhav

For each weekday it tries, in order, the file layouts NSE has used (names are written from
documentation; --probe tells you which one answers).  Files are cached; re-running resumes.  A 404
on a weekday is recorded as a holiday.  Be polite: ~1 request/second, and NSE may throttle or
require a browser-like User-Agent, which is set below.  Check NSE's terms of use before bulk
downloading.  Standard library only.
"""
import argparse
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtester.bhavcopy import check_day  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Accept": "*/*"}
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def candidates(d: date):
    """(layout, url) in the order they should be tried for date ``d``."""
    ddmmyyyy = d.strftime("%d%m%Y")
    mon = MON[d.month - 1]
    out = []
    if d >= date(2024, 7, 8):
        out.append(("udiff", f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"))
    out.append(("secfull", f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"))
    out.append(("legacy", f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{d.year}/{mon}/cm{d.day:02d}{mon}{d.year}bhav.csv.zip"))
    return out


class Blocked(Exception):
    """NSE answered 403/429/5xx or the network failed repeatedly: NOT evidence of a holiday."""


def fetch(url: str, timeout=30, tries=4) -> bytes | None:
    """Bytes on success, None only on a clean 404 (file does not exist).

    Anything else (403 throttling, 429, 5xx, timeouts) is retried with back-off and then raises
    Blocked.  A throttled request must never be mistaken for a holiday, or real trading days would be
    cached as 'no data' and silently dropped from the backtest.
    """
    last = None
    for k in range(tries):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(5 * (k + 1))
    raise Blocked(f"{url} -> {last}")


def to_text(blob: bytes) -> str:
    if blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            return z.read(z.namelist()[0]).decode("utf-8", "replace")
    return blob.decode("utf-8", "replace")


def get_day(d: date, out: Path, log=print):
    """Cache one weekday.  A downloaded body is accepted only if it really is that day's bhavcopy
    (``check_day``): NSE has answered with XML error pages, and answered holidays with the PREVIOUS
    day's file.  A cached file that fails the check is deleted and fetched again."""
    f = out / f"{d:%Y-%m-%d}.csv"
    if f.exists():
        why = check_day(d, f.read_text(encoding="utf-8", errors="replace"))
        if why is None:
            return "cached"
        log(f"{d} cached file rejected ({why}); fetching again")
        f.unlink()
    if (out / f"{d:%Y-%m-%d}.holiday").exists():
        return "holiday"
    for layout, url in candidates(d):
        blob = fetch(url)
        if blob:
            text = to_text(blob)
            why = check_day(d, text)
            if why is None:
                f.write_text(text, encoding="utf-8")
                return layout
            if not why.startswith("file holds"):
                # garbage (an XML/HTML error page, an empty body): NSE is not telling us the day is a holiday
                raise Blocked(f"{url} returned something that is not a bhavcopy ({why})")
            log(f"{d} {layout}: {why}")   # another day's file: a holiday answered with stale data
        time.sleep(0.3)
    (out / f"{d:%Y-%m-%d}.holiday").write_text("")
    return "none"


def download(start: date, end: date, out: Path, recheck_after: date | None = None, log=print) -> int:
    """Fetch every missing weekday in [start, end] into ``out``; returns the number of weekdays visited.

    ``recheck_after``: '.holiday' markers on or after this date are deleted first.  NSE publishes the
    day's file after the close, so a 404 for a very recent day may mean "not yet", not "holiday"."""
    out.mkdir(parents=True, exist_ok=True)
    if recheck_after is not None:
        for f in out.glob("*.holiday"):
            if date.fromisoformat(f.stem) >= recheck_after:
                f.unlink()
    d, n = start, 0
    while d <= end:
        if d.weekday() < 5:
            tag = get_day(d, out, log)
            n += 1
            if n % 25 == 0 or tag not in ("cached", "holiday"):
                log(f"{d} {tag}")
            if tag not in ("cached", "holiday"):
                time.sleep(1.0)
        d += timedelta(days=1)
    log(f"done -> {out}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start"); ap.add_argument("--end"); ap.add_argument("--out", default="nse_bhav")
    ap.add_argument("--probe", help="YYYY-MM-DD: fetch one day and print the header")
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.probe:
        d = date.fromisoformat(a.probe)
        for layout, url in candidates(d):
            blob = fetch(url)
            print(f"{layout:8s} {'OK ' if blob else 'no '} {url}")
            if blob:
                print("  header:", to_text(blob).splitlines()[0])
                break
        return
    try:
        download(date.fromisoformat(a.start), date.fromisoformat(a.end), out)
    except Blocked as e:
        sys.exit(f"STOPPED: {e}\nNothing was cached for that day. Wait a few minutes (or try another "
                 "network) and run again; it resumes where it stopped.")


if __name__ == "__main__":
    sys.exit(main())
