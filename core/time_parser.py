"""
JARVIS Time Parser Engine
Converts natural language time expressions to exact ISO 8601 timestamps.
Deterministic — no LLM required.

Handles:
  "tomorrow at 4pm"
  "tonight 8"
  "next Monday 10am"
  "in 2 hours"
  "1 hour earlier"
  "shift by 30 mins"
  "this evening"
  "block 4 to 8"
  "Friday afternoon"
"""

import re
from datetime import datetime, timedelta, date
from typing import Optional, Tuple
import pytz

from config.settings import USER_PROFILE
from core.logger import get_logger

log = get_logger("time_parser")


def _tz() -> pytz.BaseTzInfo:
    try:
        return pytz.timezone(USER_PROFILE.get("timezone", "UTC"))
    except Exception:
        return pytz.UTC


def now_local() -> datetime:
    return datetime.now(_tz())


class TimeParser:
    """
    Stateless time parser. All methods are pure functions of (text, reference_time).
    reference_time defaults to now() if not provided.
    """

    # ─── Weekday map ────────────────────────────
    WEEKDAYS = {
        "monday": 0, "mon": 0,
        "tuesday": 1, "tue": 1, "tues": 1,
        "wednesday": 2, "wed": 2,
        "thursday": 3, "thu": 3, "thurs": 3,
        "friday": 4, "fri": 4,
        "saturday": 5, "sat": 5,
        "sunday": 6, "sun": 6,
    }

    # ─── Time-of-day anchors ─────────────────────
    TOD_ANCHORS = {
        "morning": 9,
        "mid-morning": 10,
        "noon": 12,
        "midday": 12,
        "lunch": 12,
        "afternoon": 14,
        "mid-afternoon": 15,
        "evening": 18,
        "tonight": 20,
        "night": 20,
        "midnight": 0,
        "dawn": 6,
        "sunrise": 6,
        "sunset": 18,
    }

    # Anchors longest-first so "midnight" wins over "night" and
    # "afternoon" wins over "noon". Built once at class definition time.
    _ANCHORS_BY_LENGTH = None   # populated below the class body

    # A bare day reference ("monday", "next week") carries no time. Calendar
    # apps default such an entry to the start of the working day rather than
    # failing, so we do the same.
    DEFAULT_HOUR = 9

    @classmethod
    def parse(cls, text: str, ref: datetime = None) -> Optional[datetime]:
        """
        Main entry: parse a natural language time string.
        Returns a timezone-aware datetime or None if unparseable.
        """
        if not text:
            return None

        ref = ref or now_local()
        t = text.lower().strip()
        tz = _tz()

        # Try strategies in order of specificity

        # 1. ISO / standard formats
        result = cls._parse_iso(text, tz)
        if result:
            return result

        # 2. Relative: "in X hours/minutes/days"
        result = cls._parse_relative(t, ref)
        if result:
            return result

        # 3. Shift: "1 hour earlier", "30 mins later", "shift by X"
        result = cls._parse_shift(t, ref)
        if result:
            return result

        # 4. Named day + optional time
        result = cls._parse_named_day(t, ref, tz)
        if result:
            return result

        # 5. Time only (assume today or tomorrow)
        result = cls._parse_time_only(t, ref, tz)
        if result:
            return result

        log.warning(f"TimeParser could not parse: '{text}'")
        return None

    @classmethod
    def parse_range(cls, text: str, ref: datetime = None) -> Tuple[Optional[datetime], Optional[datetime]]:
        """
        Parse a time range like "4 to 8", "10am-12pm", "9 to 11:30".
        Returns (start, end) datetimes.
        """
        ref = ref or now_local()
        t = text.lower().strip()

        # Pattern: "X to Y" or "X-Y" or "X–Y"
        range_pat = re.search(
            r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:to|-|–)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)",
            t,
        )
        if range_pat:
            # The range regex captures only the two clock values, so any day
            # word in the surrounding text ("tomorrow 2 to 4") was being thrown
            # away and both ends landed on whatever day the bare time implied.
            # Re-attach it to each end before parsing.
            day_pat = re.search(
                r"\b(today|tomorrow|yesterday|next\s+week|"
                r"mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:r|rs|rsday)?|"
                r"fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b", t)
            prefix = (day_pat.group(0) + " ") if day_pat else ""

            start = cls.parse(prefix + range_pat.group(1), ref)
            end = cls.parse(prefix + range_pat.group(2), start or ref)

            if start and end:
                # Place the end time on the start's date, then walk it forward
                # in 12-hour steps until it is genuinely after the start.
                #
                # Without this, "block 4 to 8" produced 16:00 today -> 08:00
                # tomorrow: a sixteen-hour study block. The end had no am/pm, so
                # it resolved to 08:00, which had already passed, so it rolled to
                # the next day - and the old guard only fired when end <= start.
                end = start.replace(hour=end.hour, minute=end.minute,
                                    second=0, microsecond=0)
                while end <= start:
                    end += timedelta(hours=12)
            return start, end

        return None, None

    # ─── Strategy implementations ───────────────

    @classmethod
    def _parse_iso(cls, text: str, tz) -> Optional[datetime]:
        formats = [
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M%z",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d",
            "%d/%m/%Y %H:%M",
            "%d/%m/%Y",
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(text.strip(), fmt)
                if dt.tzinfo is None:
                    dt = tz.localize(dt)
                return dt
            except ValueError:
                continue
        return None

    @classmethod
    def _parse_relative(cls, t: str, ref: datetime) -> Optional[datetime]:
        # "in X minutes/hours/days"
        m = re.search(r"in\s+(\d+)\s+(minute|min|hour|hr|day|week)s?", t)
        if m:
            n = int(m.group(1))
            unit = m.group(2)
            delta_map = {
                "minute": timedelta(minutes=n), "min": timedelta(minutes=n),
                "hour": timedelta(hours=n), "hr": timedelta(hours=n),
                "day": timedelta(days=n),
                "week": timedelta(weeks=n),
            }
            return ref + delta_map.get(unit, timedelta())

        # "X minutes/hours from now"
        m = re.search(r"(\d+)\s+(minute|min|hour|hr|day)s?\s+(?:from\s+now|later)", t)
        if m:
            n = int(m.group(1))
            unit = m.group(2)
            delta_map = {
                "minute": timedelta(minutes=n), "min": timedelta(minutes=n),
                "hour": timedelta(hours=n), "hr": timedelta(hours=n),
                "day": timedelta(days=n),
            }
            return ref + delta_map.get(unit, timedelta())

        return None

    @classmethod
    def _parse_shift(cls, t: str, ref: datetime) -> Optional[datetime]:
        """Handle "1 hour earlier", "30 mins later", "shift by 45 minutes"."""
        m = re.search(
            r"(?:shift\s+(?:by\s+)?)?(\d+)\s*(minute|min|hour|hr)s?\s*(earlier|later|forward|back)",
            t,
        )
        if m:
            n = int(m.group(1))
            unit = m.group(2)
            direction = m.group(3)

            minutes = n if unit in ("minute", "min") else n * 60
            if direction in ("earlier", "back"):
                minutes = -minutes

            return ref + timedelta(minutes=minutes)

        return None

    @classmethod
    def _parse_named_day(cls, t: str, ref: datetime, tz) -> Optional[datetime]:
        hour, minute = cls._extract_time_component(t)

        # A day with no time attached — "monday", "next week", "tomorrow".
        # _extract_time_component signals "nothing found" with -1, which used to
        # be passed straight into datetime.replace(hour=-1) and raised
        # ValueError: hour must be in 0..23. Two of the most ordinary inputs the
        # parser can receive crashed the caller.
        if hour == -1:
            hour, minute = cls.DEFAULT_HOUR, 0

        # "today"
        if "today" in t:
            base = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
            return base

        # "tomorrow"
        if "tomorrow" in t:
            base = (ref + timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
            return base

        # "yesterday"
        if "yesterday" in t:
            base = (ref - timedelta(days=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
            return base

        # "next week"
        if re.search(r"next\s+week", t):
            base = (ref + timedelta(weeks=1)).replace(hour=hour, minute=minute, second=0, microsecond=0)
            return base

        # Named weekday: "next monday", "this friday", "on wednesday"
        for name, wd in cls.WEEKDAYS.items():
            if re.search(rf"\b{name}\b", t):
                days_ahead = (wd - ref.weekday()) % 7
                # "next X" always means at least 7 days away
                if "next" in t and days_ahead == 0:
                    days_ahead = 7
                elif days_ahead == 0:
                    days_ahead = 7  # same weekday = next occurrence
                base = (ref + timedelta(days=days_ahead)).replace(
                    hour=hour, minute=minute, second=0, microsecond=0
                )
                return base

        return None

    @classmethod
    def _parse_time_only(cls, t: str, ref: datetime, tz) -> Optional[datetime]:
        """Parse bare times: "4pm", "16:00", "8:30", "tonight"."""
        hour, minute = cls._extract_time_component(t)

        if hour == -1:
            return None

        # Build candidate datetime for today
        candidate = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)

        # If it's already past, assume tomorrow
        if candidate <= ref:
            candidate += timedelta(days=1)

        return candidate

    @classmethod
    def _extract_time_component(cls, t: str) -> Tuple[int, int]:
        """
        Extract hour and minute from text. Returns (-1, 0) if not found.
        Priority: explicit time > time-of-day anchor.
        """
        # Explicit time: "4:30pm", "16:30", "4pm", "4 pm", "16h"
        m = re.search(
            r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
            t,
        )
        if m:
            hour = int(m.group(1))
            minute = int(m.group(2)) if m.group(2) else 0
            ampm = m.group(3)

            if ampm == "pm" and hour < 12:
                hour += 12
            elif ampm == "am" and hour == 12:
                hour = 0
            elif ampm is None:
                # Heuristic: bare numbers 1-6 with no am/pm → likely pm
                if 1 <= hour <= 6:
                    hour += 12

            if 0 <= hour <= 23:
                return hour, minute

        # Time-of-day anchors.
        #
        # Matched longest-first and on word boundaries. Plain substring matching
        # in dict order silently mis-resolved any anchor that contains another:
        # "night" is inside "midnight", so midnight resolved to 20:00, and
        # "noon" is inside "afternoon", so afternoon resolved to 12:00.
        for anchor in cls._ANCHORS_BY_LENGTH:
            if re.search(rf"\b{re.escape(anchor)}\b", t):
                return cls.TOD_ANCHORS[anchor], 0

        return -1, 0

    @classmethod
    def format_iso(cls, dt: datetime) -> str:
        """Format datetime as ISO 8601 string."""
        return dt.isoformat()

    @classmethod
    def format_human(cls, dt: datetime) -> str:
        """Format datetime for human display."""
        return dt.strftime("%A %d %b at %H:%M")

    @classmethod
    def duration_minutes(cls, text: str) -> Optional[int]:
        """
        Extract duration in minutes from text.
        "2 hours" → 120, "90 mins" → 90, "1.5 hours" → 90, "all day" → 480
        """
        t = text.lower()

        if "all day" in t or "full day" in t:
            return 480

        # "X.Y hours"
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hour|hr)s?", t)
        if m:
            return int(float(m.group(1)) * 60)

        # "X minutes/mins"
        m = re.search(r"(\d+)\s*(?:minute|min)s?", t)
        if m:
            return int(m.group(1))

        return None


# Longest anchors first, so containment collisions resolve to the longer match.
TimeParser._ANCHORS_BY_LENGTH = sorted(TimeParser.TOD_ANCHORS, key=len, reverse=True)
