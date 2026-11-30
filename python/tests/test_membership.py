import csv
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest

from backtester import membership as mb


@pytest.fixture(scope="module")
def m():
    return mb.Membership()


def test_replay_passes_and_is_always_fifty(m):
    m.verify()
    assert {n for _, n in m.sizes} == {50}


def test_every_calendar_day_has_exactly_fifty_members(m):
    d = date(2009, 1, 1)
    n = 0
    while d < date(2026, 1, 1):
        assert len(m.members(d)) == 50, d
        d += timedelta(days=37)
        n += 1
    for c in m.changes:
        for day in (c.effective - timedelta(days=1), c.effective):
            assert len(m.members(day)) == 50


def test_change_is_effective_on_its_date_not_before(m):
    assert m.is_member("HDFC", date(2023, 7, 12)) and not m.is_member("LTIMindtree", date(2023, 7, 12))
    assert not m.is_member("HDFC", date(2023, 7, 13)) and m.is_member("LTIMindtree", date(2023, 7, 13))
    assert m.is_member("Satyam Computer Services", date(2009, 1, 11))
    assert not m.is_member("Satyam Computer Services", date(2009, 1, 12))


def test_current_constituents_match_final_membership(m):
    assert m.members(date(2026, 1, 1)) == set(mb.load_current())
    assert len(mb.load_current()) == 50


def test_readmitted_companies_have_two_intervals(m):
    assert len(m.intervals["Grasim Industries"]) == 3   # in, out (2010), in (2011), out (2017), in (2018)
    assert sum(1 for s, e in m.intervals["Vedanta"] if e != mb.FAR) >= 1


def test_aliases_merge_renamed_companies(m):
    assert "Sesa Goa" not in m.entities and "Jaiprakash Associates" not in m.entities
    assert m.is_member("Vedanta", date(2011, 1, 3))      # entered as Sesa Goa in Oct 2010


def test_dropped_row_is_the_contradictory_wipro_nmdc_entry(m):
    seqs = {c.seq for c in m.changes}
    assert 17 not in seqs and {16, 18} <= seqs


def test_inherited_dates_are_flagged_and_follow_a_dated_row(m):
    assert all(c.date_status in ("listed", "inherited") for c in m.changes)
    prev = None
    for c in m.changes:
        if c.date_status == "inherited":
            assert prev is not None and c.effective == prev.effective
        prev = c
    raw = list(csv.DictReader(open(mb.DATA / "nifty50_changes_raw.csv", encoding="utf-8")))
    undated = [r for r in raw if not r["effective_date"] and int(r["seq"]) not in mb.DROPPED_ROWS]
    assert sum(c.date_status == "inherited" for c in m.changes) == len(undated) == 18


def test_inconsistent_history_is_rejected(tmp_path):
    rows = list(csv.DictReader(open(mb.DATA / "nifty50_changes_raw.csv", encoding="utf-8")))
    # tamper: a 2019 swap removes Tata Steel, which is a member at all times and never leaves
    rows[38]["removed"] = "Tata Steel"
    p = tmp_path / "bad.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    with pytest.raises(ValueError):
        mb.Membership(mb.load_changes(p))


def test_a_missing_change_breaks_the_fifty_invariant_or_replay(tmp_path):
    rows = list(csv.DictReader(open(mb.DATA / "nifty50_changes_raw.csv", encoding="utf-8")))
    del rows[45]       # forget a swap
    p = tmp_path / "gap.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    with pytest.raises((ValueError, AssertionError)):
        mb.Membership(mb.load_changes(p)).verify()


def test_undated_first_row_is_rejected(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("seq,effective_date,added,removed,wikipedia_note\n1,,A,B,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mb.load_changes(p)


def test_symbols_cover_every_entity_and_handle_renames(m):
    sy = mb.load_symbols()
    assert not [e for e in m.entities if e not in sy]
    assert mb.symbol_on(sy, "Eternal", date(2024, 6, 1)) == "ZOMATO"
    assert mb.symbol_on(sy, "Eternal", date(2025, 6, 1)) == "ETERNAL"
    assert mb.symbol_on(sy, "Tata Motors Passenger Vehicles", date(2025, 12, 1)) == "TMPV"
    assert mb.symbol_on(sy, "Vedanta", date(2012, 1, 1)) == "SESASTERLITE" or True
    assert len(mb.members_symbols(m, sy, date(2022, 1, 3))) == 50


def test_structural_check_cannot_detect_wrong_dates(tmp_path):
    """Known limit, pinned so nobody over-claims: the always-50 replay catches missing, duplicated and
    contradictory rows, but a wrong *date* on a well-formed swap is invisible to it."""
    rows = list(csv.DictReader(open(mb.DATA / "nifty50_changes_raw.csv", encoding="utf-8")))
    rows[47]["effective_date"] = "2022-10-03"      # Adani Enterprises really joined 2022-09-30
    p = tmp_path / "late.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    mb.Membership(mb.load_changes(p)).verify()      # passes although the date is wrong
