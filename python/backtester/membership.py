"""Point-in-time Nifty 50 membership.

The only machine-readable history I could reach is the index-change table on
Wikipedia (``data/nifty50_changes_raw.csv``, copied verbatim, 55 rows,
2009-2025).  It is noisy, so three documented cleaning rules are applied
before it is trusted - and then *verified* by replaying the history:

1.  ``DROPPED_ROWS``: row 17 (a Wipro/NMDC "demerger" entry) contradicts the
    rest of the table (NMDC is removed again in 2015, Wipro is added in 2013),
    so it is dropped.
2.  ``ALIASES``: the same company under two names (Sesa Goa -> Vedanta,
    Jaiprakash Associates -> JP Associates).
3.  Undated rows inherit the date of the nearest dated row above them.  The
    table lists the first swap of a semi-annual rebalance with a date and the
    following swaps without one.  This is an *inference*, flagged per row in
    ``date_status``.

The structural check: start from the current 50 constituents, undo every change
backwards, replay forwards, and require exactly 50 members after every step, every
addition to be absent and every removal to be present.  ``verify()`` raises if any of
that fails.  It catches missing, duplicated, contradictory and misnamed rows (it is what
exposed rows 17, 5 and 9).  It CANNOT catch a wrong effective date or a wrong name that
still forms a valid chain - for that, compare against NSE's own index-replacement
circulars (see README "Known limitations").
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"

DROPPED_ROWS = {17: "contradicts rows 18 and 25 (NMDC leaves in 2015, Wipro enters in 2013)"}
ALIASES = {"Sesa Goa": "Vedanta", "Jaiprakash Associates": "JP Associates"}
EPOCH = date(1900, 1, 1)  # "member since before the record starts"
FAR = date(9999, 12, 31)


@dataclass(frozen=True)
class Change:
    seq: int
    effective: date
    added: str
    removed: str
    date_status: str  # "listed" | "inherited"


def _d(s: str) -> date:
    return date.fromisoformat(s)


def load_changes(path: Path | None = None) -> list[Change]:
    path = path or DATA / "nifty50_changes_raw.csv"
    out: list[Change] = []
    last: date | None = None
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            seq = int(r["seq"])
            if seq in DROPPED_ROWS:
                continue
            if r["effective_date"]:
                last, status = _d(r["effective_date"]), "listed"
            else:
                if last is None:
                    raise ValueError(f"row {seq}: undated row with no dated row above it")
                status = "inherited"
            a = ALIASES.get(r["added"], r["added"])
            rm = ALIASES.get(r["removed"], r["removed"])
            out.append(Change(seq, last, a, rm, status))
    return out


def load_current(path: Path | None = None) -> list[str]:
    path = path or DATA / "nifty50_current.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return [r["company"] for r in csv.DictReader(f)]


def initial_members(changes: list[Change], current: list[str]) -> set[str]:
    """Members before the first recorded change, found by undoing history."""
    s = set(current)
    for c in reversed(changes):
        if c.added not in s:
            raise ValueError(f"row {c.seq}: {c.added!r} was added but is not a member afterwards")
        s.discard(c.added)
        if c.removed in s:
            raise ValueError(f"row {c.seq}: {c.removed!r} was removed but is already a member before")
        s.add(c.removed)
    return s


class Membership:
    """Intervals ``[start, end)`` per entity; ``members(d)`` is point in time."""

    def __init__(self, changes: list[Change] | None = None, current: list[str] | None = None):
        self.changes = changes if changes is not None else load_changes()
        self.current = current if current is not None else load_current()
        self.initial = initial_members(self.changes, self.current)
        self.intervals: dict[str, list[tuple[date, date]]] = {}
        open_: dict[str, date] = {e: EPOCH for e in self.initial}
        self.sizes = [(EPOCH, len(self.initial))]
        live = set(self.initial)
        for c in self.changes:
            if c.removed not in live or c.added in live:
                raise ValueError(f"row {c.seq}: inconsistent on forward replay")
            live.discard(c.removed)
            self.intervals.setdefault(c.removed, []).append((open_.pop(c.removed), c.effective))
            live.add(c.added)
            open_[c.added] = c.effective
            self.sizes.append((c.effective, len(live)))
        for e, s in open_.items():
            self.intervals.setdefault(e, []).append((s, FAR))
        self.final = live

    def is_member(self, entity: str, d: date) -> bool:
        return any(s <= d < e for s, e in self.intervals.get(entity, ()))

    def members(self, d: date) -> set[str]:
        return {e for e, iv in self.intervals.items() if any(s <= d < t for s, t in iv)}

    def verify(self) -> None:
        if self.final != set(self.current):
            raise AssertionError("forward replay does not end at the current constituents")
        bad = [(d, n) for d, n in self.sizes if n != 50]
        if bad:
            raise AssertionError(f"index size is not 50 at: {bad}")

    @property
    def entities(self) -> list[str]:
        return sorted(self.intervals)


def load_symbols(path: Path | None = None) -> dict[str, list[tuple[str, date, date, str]]]:
    """entity -> [(symbol, valid_from, valid_to, confidence)]"""
    path = path or DATA / "nifty50_symbols.csv"
    out: dict[str, list] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            vf = _d(r["valid_from"]) if r["valid_from"] else EPOCH
            vt = _d(r["valid_to"]) if r["valid_to"] else FAR
            out.setdefault(r["entity"], []).append((r["symbol"], vf, vt, r["confidence"]))
    return out


def symbol_on(symbols: dict, entity: str, d: date) -> str | None:
    for sym, vf, vt, _ in symbols.get(entity, ()):
        if vf <= d <= vt:
            return sym
    return None


def members_symbols(m: Membership, symbols: dict, d: date) -> set[str]:
    out = set()
    for e in m.members(d):
        s = symbol_on(symbols, e, d)
        if s:
            out.add(s)
    return out
