"""
JARVIS Google Calendar Tool
Read/write events, find free time, schedule study blocks, set reminders.
"""

import json
from datetime import datetime, timedelta, timezone
from typing import Optional
import pytz

from tools.google.auth import get_auth
from tools.registry import ToolResult
from config.settings import USER_PROFILE


def _user_tz() -> pytz.BaseTzInfo:
    try:
        return pytz.timezone(USER_PROFILE.get("timezone", "UTC"))
    except Exception:
        return pytz.UTC


def _parse_dt(dt_str: str) -> Optional[datetime]:
    """Parse ISO datetime string, handling various formats."""
    formats = [
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(dt_str.replace("Z", "+00:00"), fmt)
            if dt.tzinfo is None:
                dt = _user_tz().localize(dt)
            return dt
        except ValueError:
            continue
    return None


def _format_event(event: dict) -> str:
    """Format a calendar event for display."""
    summary = event.get("summary", "No title")
    start = event.get("start", {})
    end = event.get("end", {})

    start_str = start.get("dateTime", start.get("date", ""))
    end_str = end.get("dateTime", end.get("date", ""))

    try:
        if "T" in start_str:
            dt = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
            dt_local = dt.astimezone(_user_tz())
            start_fmt = dt_local.strftime("%a %d %b · %H:%M")
        else:
            start_fmt = start_str
    except Exception:
        start_fmt = start_str

    location = event.get("location", "")
    description = event.get("description", "")
    event_id = event.get("id", "")

    parts = [f"• {summary} — {start_fmt}"]
    if location:
        parts.append(f"  Location: {location}")
    if description:
        parts.append(f"  {description[:100]}")
    parts.append(f"  [id: {event_id[:12]}...]")

    return "\n".join(parts)


class CalendarTool:

    @staticmethod
    def list_events(
        days_ahead: int = 7,
        max_results: int = 15,
        calendar_id: str = "primary",
        query: str = "",
    ) -> dict:
        """List upcoming events."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated. Run /google auth first.")

            service = auth.get_calendar()
            tz = _user_tz()
            now = datetime.now(tz)
            time_max = now + timedelta(days=days_ahead)

            params = {
                "calendarId": calendar_id,
                "timeMin": now.isoformat(),
                "timeMax": time_max.isoformat(),
                "maxResults": max_results,
                "singleEvents": True,
                "orderBy": "startTime",
            }
            if query:
                params["q"] = query

            result = service.events().list(**params).execute()
            events = result.get("items", [])

            if not events:
                return ToolResult.ok(
                    f"No events in the next {days_ahead} days."
                )

            lines = [f"Upcoming events (next {days_ahead} days):\n"]
            for e in events:
                lines.append(_format_event(e))
                lines.append("")

            return ToolResult.ok("\n".join(lines))

        except Exception as e:
            return ToolResult.err(f"Calendar list failed: {e}")

    @staticmethod
    def create_event(
        title: str,
        start: str,
        end: str = "",
        description: str = "",
        location: str = "",
        duration_minutes: int = 60,
        calendar_id: str = "primary",
        reminder_minutes: int = 15,
    ) -> dict:
        """Create a calendar event."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_calendar()
            tz = _user_tz()

            # Parse start time
            start_dt = _parse_dt(start)
            if not start_dt:
                return ToolResult.err(f"Could not parse start time: '{start}'")

            # Parse or compute end time
            if end:
                end_dt = _parse_dt(end)
                if not end_dt:
                    end_dt = start_dt + timedelta(minutes=duration_minutes)
            else:
                end_dt = start_dt + timedelta(minutes=duration_minutes)

            event_body = {
                "summary": title,
                "start": {
                    "dateTime": start_dt.isoformat(),
                    "timeZone": str(tz),
                },
                "end": {
                    "dateTime": end_dt.isoformat(),
                    "timeZone": str(tz),
                },
                "reminders": {
                    "useDefault": False,
                    "overrides": [
                        {"method": "popup", "minutes": reminder_minutes},
                    ],
                },
            }

            if description:
                event_body["description"] = description
            if location:
                event_body["location"] = location

            # ✅ CREATE EVENT (ALWAYS RUNS)
                created = service.events().insert(
                    calendarId=calendar_id, body=event_body
                ).execute()

                # 🔥 STORE EVENT ID LOCALLY
                try:
                    import os
                    memory_path = "data/event_memory.json"

                    if os.path.exists(memory_path):
                        with open(memory_path, "r") as f:
                            memory = json.load(f)
                    else:
                        memory = []

                    memory.append({
                        "summary": title,
                        "event_id": created.get("id")
                    })

                    with open(memory_path, "w") as f:
                        json.dump(memory, f, indent=2)

                except Exception as e:
                    print(f"[Event memory error] {e}")

                # ✅ RETURN RESPONSE
                link = created.get("htmlLink", "")
                start_fmt = start_dt.astimezone(tz).strftime("%a %d %b at %H:%M")

                return ToolResult.ok(
                    f"Event created: '{title}'\n"
                    f"  When: {start_fmt} ({duration_minutes} min)\n"
                    f"  Link: {link}"
)


        except Exception as e:
            return ToolResult.err(f"Create event failed: {e}")
   
    @staticmethod
    def update_event(
        event_id: str,
        title: str = "",
        start: str = "",
        end: str = "",
        description: str = "",
        calendar_id: str = "primary",
    ) -> dict:
        """Update an existing event."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_calendar()
            tz = _user_tz()

            # Fetch existing event
            event = service.events().get(
                calendarId=calendar_id, eventId=event_id
            ).execute()

            if title:
                event["summary"] = title
            if description:
                event["description"] = description
            if start:
                start_dt = _parse_dt(start)
                if start_dt:
                    event["start"] = {
                        "dateTime": start_dt.isoformat(),
                        "timeZone": str(tz),
                    }
            if end:
                end_dt = _parse_dt(end)
                if end_dt:
                    event["end"] = {
                        "dateTime": end_dt.isoformat(),
                        "timeZone": str(tz),
                    }

            updated = service.events().update(
                calendarId=calendar_id, eventId=event_id, body=event
            ).execute()

            return ToolResult.ok(f"Event updated: '{updated.get('summary')}'")

        except Exception as e:
            return ToolResult.err(f"Update event failed: {e}")

    @staticmethod
    def delete_event(event_id: str, calendar_id: str = "primary") -> dict:
        """Delete a calendar event."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_calendar()
            service.events().delete(
                calendarId=calendar_id, eventId=event_id
            ).execute()

            return ToolResult.ok(f"Event deleted.")

        except Exception as e:
            return ToolResult.err(f"Delete event failed: {e}")

    @staticmethod
    def find_free_slots(
        date: str,
        duration_minutes: int = 60,
        working_hours_start: int = 9,
        working_hours_end: int = 21,
    ) -> dict:
        """Find free time slots on a given day."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_calendar()
            tz = _user_tz()

            # Parse date
            try:
                day = datetime.strptime(date, "%Y-%m-%d")
                day = tz.localize(day)
            except ValueError:
                return ToolResult.err(f"Invalid date format: '{date}'. Use YYYY-MM-DD.")

            day_start = day.replace(hour=working_hours_start, minute=0)
            day_end = day.replace(hour=working_hours_end, minute=0)

            # Get events for that day
            result = service.events().list(
                calendarId="primary",
                timeMin=day_start.isoformat(),
                timeMax=day_end.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            ).execute()

            events = result.get("items", [])

            # Build busy blocks
            busy = []
            for e in events:
                s = e.get("start", {}).get("dateTime")
                en = e.get("end", {}).get("dateTime")
                if s and en:
                    busy.append((
                        datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(tz),
                        datetime.fromisoformat(en.replace("Z", "+00:00")).astimezone(tz),
                    ))

            # Find free slots
            free_slots = []
            cursor = day_start
            for b_start, b_end in sorted(busy):
                gap_minutes = (b_start - cursor).seconds // 60
                if gap_minutes >= duration_minutes:
                    free_slots.append((cursor, b_start))
                cursor = max(cursor, b_end)

            # Check remaining time
            if (day_end - cursor).seconds // 60 >= duration_minutes:
                free_slots.append((cursor, day_end))

            if not free_slots:
                return ToolResult.ok(
                    f"No free {duration_minutes}-min slots on {date} within working hours."
                )

            lines = [f"Free {duration_minutes}-min slots on {date}:\n"]
            for s, e in free_slots[:8]:
                lines.append(f"  • {s.strftime('%H:%M')} – {e.strftime('%H:%M')}")

            return ToolResult.ok("\n".join(lines))

        except Exception as ex:
            return ToolResult.err(f"Free slot search failed: {ex}")

    @staticmethod
    def get_today() -> dict:
        """Get today's full schedule."""
        tz = _user_tz()
        today = datetime.now(tz).strftime("%Y-%m-%d")
        return CalendarTool.list_events(days_ahead=1, max_results=20)

    @staticmethod
    def create_study_block(
        subject: str,
        start: str,
        duration_minutes: int = 90,
        notes: str = "",
    ) -> dict:
        """Create a focused study block with standard formatting."""
        description = f"JARVIS Study Block\nSubject: {subject}"
        if notes:
            description += f"\nNotes: {notes}"

        return CalendarTool.create_event(
            title=f"Study: {subject}",
            start=start,
            duration_minutes=duration_minutes,
            description=description,
            reminder_minutes=10,
        )
