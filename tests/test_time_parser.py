"""
The time parser is what makes "block 4 to 8 tomorrow for physics" become a real
calendar entry without a model call. It is deterministic, so it is fully
testable, and every test below is pinned to a fixed reference instant:

    Tuesday 25 August 2026, 14:30 IST

Tests marked REGRESSION correspond to bugs found by writing this suite.
"""
import pytest
from datetime import datetime, timedelta
import pytz

from core.time_parser import TimeParser

TZ = pytz.timezone("Asia/Kolkata")


@pytest.fixture
def ref():
    return TZ.localize(datetime(2026, 8, 25, 14, 30))   # a Tuesday afternoon


def hm(dt):
    return (dt.hour, dt.minute)


# ── Basic resolution ───────────────────────────────────────────────────────

def test_tomorrow_with_explicit_time(ref):
    dt = TimeParser.parse("tomorrow at 4pm", ref)
    assert dt.date() == (ref + timedelta(days=1)).date()
    assert hm(dt) == (16, 0)


def test_am_pm_respected(ref):
    assert hm(TimeParser.parse("8pm", ref)) == (20, 0)
    assert hm(TimeParser.parse("tomorrow 8am", ref)) == (8, 0)


def test_relative_offset(ref):
    assert TimeParser.parse("in 2 hours", ref) == ref + timedelta(hours=2)


def test_shift_backwards(ref):
    assert TimeParser.parse("1 hour earlier", ref) == ref - timedelta(hours=1)


def test_named_weekday_is_in_the_future(ref):
    dt = TimeParser.parse("next monday 10am", ref)
    assert dt > ref and dt.weekday() == 0 and hm(dt) == (10, 0)


def test_result_is_timezone_aware(ref):
    assert TimeParser.parse("tomorrow at 4pm", ref).tzinfo is not None


def test_unparseable_returns_none(ref):
    assert TimeParser.parse("kjhsdfkjh", ref) is None
    assert TimeParser.parse("", ref) is None
    assert TimeParser.parse(None, ref) is None


# ── REGRESSION: bare day references used to crash ──────────────────────────

@pytest.mark.parametrize("text", ["monday", "next week", "tomorrow", "friday", "today"])
def test_bare_day_reference_does_not_crash(text, ref):
    """_extract_time_component returns -1 when no time is present, and that was
    passed into datetime.replace(hour=-1) -> ValueError: hour must be in 0..23."""
    dt = TimeParser.parse(text, ref)
    assert dt is not None
    assert hm(dt) == (TimeParser.DEFAULT_HOUR, 0)


# ── REGRESSION: anchor substring collisions ────────────────────────────────

def test_midnight_is_midnight(ref):
    """"night" is a substring of "midnight" and was matched first, so midnight
    resolved to 20:00."""
    assert hm(TimeParser.parse("midnight", ref)) == (0, 0)


def test_afternoon_is_not_noon(ref):
    """"noon" is a substring of "afternoon", so afternoon resolved to 12:00."""
    assert hm(TimeParser.parse("friday afternoon", ref)) == (14, 0)


def test_tonight_still_resolves(ref):
    assert hm(TimeParser.parse("tonight", ref)) == (20, 0)


# ── REGRESSION: ranges ─────────────────────────────────────────────────────

def test_range_end_is_after_start(ref):
    """"block 4 to 8" produced 16:00 today -> 08:00 tomorrow: a 16-hour block."""
    start, end = TimeParser.parse_range("block 4 to 8", ref)
    assert start < end
    assert (end - start) == timedelta(hours=4)
    assert hm(start) == (16, 0) and hm(end) == (20, 0)


def test_range_keeps_day_context(ref):
    """The range regex captured only the clock values, discarding "tomorrow"."""
    start, end = TimeParser.parse_range("tomorrow 2 to 4", ref)
    tomorrow = (ref + timedelta(days=1)).date()
    assert start.date() == tomorrow and end.date() == tomorrow
    assert (end - start) == timedelta(hours=2)


@pytest.mark.parametrize("text,hours", [
    ("4 to 6 for physics", 2),
    ("from 10am to 12pm", 2),
    ("9 to 11:30", 2.5),
    ("block 4 to 8", 4),
])
def test_ranges_have_sane_durations(text, hours, ref):
    start, end = TimeParser.parse_range(text, ref)
    assert start and end and start < end
    assert (end - start).total_seconds() / 3600 == pytest.approx(hours)
    assert (end - start) < timedelta(hours=12), "no range should span half a day"


def test_range_on_unparseable_text(ref):
    assert TimeParser.parse_range("no times here at all", ref) == (None, None)


# ── Durations ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,minutes", [
    ("30 minutes", 30), ("2 hours", 120), ("90 mins", 90),
])
def test_duration_minutes(text, minutes):
    assert TimeParser.duration_minutes(text) == minutes


def test_duration_unparseable_is_none():
    assert TimeParser.duration_minutes("zzz") is None
    assert TimeParser.duration_minutes("") is None
