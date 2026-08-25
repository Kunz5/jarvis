"""
JARVIS Intent Router
Deterministic pre-LLM classification layer.

Classifies domain + action from raw user input using:
  - keyword detection
  - regex patterns
  - heuristic scoring

This layer OVERRIDES the LLM when confidence >= threshold.
The LLM is consulted only when confidence is low.

No external dependencies. No LLM calls. Always fast.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from core.logger import get_logger, EventLogger
from core.time_parser import TimeParser
from core.state_manager import StateManager

log = get_logger("intent_router")

# Confidence threshold to skip LLM entirely
ROUTER_CONFIDENCE_THRESHOLD = 0.80


@dataclass
class RouteResult:
    domain: str                    # "calendar" | "gmail" | "drive" | "system" | "chat"
    action: str                    # e.g. "create_event", "list_inbox", "search_files"
    tool: str                      # exact tool name in registry
    params: dict                   # extracted parameters (may be partial)
    confidence: float              # 0.0–1.0
    method: str                    # "keyword" | "regex" | "heuristic" | "reference"
    requires_llm_params: bool      # True if LLM should fill in missing params
    raw_input: str                 # original input for reference
    reference_entity: Optional[object] = None  # resolved entity if "it"/"that" used


# ─────────────────────────────────────────────
# Domain signal tables
# ─────────────────────────────────────────────

CALENDAR_CREATE = [
    "schedule", "create event", "add event", "block", "book",
    "set up", "put on calendar", "add to calendar", "study session",
    "study block", "meeting", "remind me at", "add a",
]
CALENDAR_READ = [
    "what's on", "what do i have", "show calendar", "my schedule",
    "today's events", "upcoming", "what's happening", "do i have anything",
    "free time", "free slot", "when am i free", "am i free",
    "check calendar", "list events",
]
CALENDAR_UPDATE = [
    "reschedule", "move event", "change event", "update event",
    "shift event", "edit event", "push back", "move meeting",
    "change time", "earlier", "later",
]
CALENDAR_DELETE = [
    "cancel event", "delete event", "remove event", "cancel meeting",
    "remove from calendar",
]

GMAIL_READ = [
    "check email", "read email", "show inbox", "my emails",
    "unread", "latest email", "new emails", "any emails",
    "what emails", "check inbox",
]
GMAIL_SEARCH = [
    "find email", "search email", "email from", "email about",
    "emails from", "any mail from",
]
GMAIL_DRAFT = [
    "draft email", "write email", "compose email", "write a message",
    "prepare email", "draft a", "write to",
]
GMAIL_SEND = [
    "send email", "send it", "send the email", "send the draft",
    "send that", "send the message",
]
GMAIL_REPLY = [
    "reply", "reply to", "respond to", "write back",
]

DRIVE_LIST = [
    "show drive", "list files", "my files", "drive files",
    "what's in drive", "files in",
]
DRIVE_SEARCH = [
    "find file", "search drive", "find in drive", "look for file",
    "find document", "find my",
]
DRIVE_READ = [
    "read file", "open file", "show file", "view file",
    "read document", "open document",
]
DRIVE_UPLOAD = [
    "upload", "upload to drive", "save to drive",
]
DRIVE_CREATE = [
    "create doc", "new doc", "create document", "new document",
    "create folder", "new folder",
]

REFERENCE_SIGNALS = [
    "send it", "send that", "do it", "it", "that", "this",
    "the event", "the email", "the draft", "the meeting",
    "that event", "that email", "that draft", "that meeting",
    "the last", "the previous",
]


class IntentRouter:
    """
    Stateless intent router. Given raw user input, returns a RouteResult.
    Uses StateManager for reference resolution.
    """

    def __init__(self):
        self._state = StateManager.get()
        self._tp = TimeParser()

    def route(self, user_input: str) -> Optional[RouteResult]:
        """
        Main routing method. Returns RouteResult if confident, None if LLM should handle.
        """
        text = user_input.strip()
        t = text.lower()

        # 1. Reference resolution pass ("send it", "delete that")
        ref_result = self._try_resolve_reference(t, text)
        if ref_result and ref_result.confidence >= ROUTER_CONFIDENCE_THRESHOLD:
            EventLogger.intent(text, ref_result.domain, ref_result.confidence, ref_result.method)
            return ref_result

        # 2. Domain scoring
        scores = {
            "calendar_create": self._score(t, CALENDAR_CREATE),
            "calendar_read":   self._score(t, CALENDAR_READ),
            "calendar_update": self._score(t, CALENDAR_UPDATE),
            "calendar_delete": self._score(t, CALENDAR_DELETE),
            "gmail_read":      self._score(t, GMAIL_READ),
            "gmail_search":    self._score(t, GMAIL_SEARCH),
            "gmail_draft":     self._score(t, GMAIL_DRAFT),
            "gmail_send":      self._score(t, GMAIL_SEND),
            "gmail_reply":     self._score(t, GMAIL_REPLY),
            "drive_list":      self._score(t, DRIVE_LIST),
            "drive_search":    self._score(t, DRIVE_SEARCH),
            "drive_read":      self._score(t, DRIVE_READ),
            "drive_upload":    self._score(t, DRIVE_UPLOAD),
            "drive_create":    self._score(t, DRIVE_CREATE),
        }

        best_action, best_score = max(scores.items(), key=lambda x: x[1])

        if best_score < 0.40:
            # No domain match — let LLM handle
            EventLogger.intent(text, "chat", best_score, "no_match")
            return None

        result = self._build_result(best_action, best_score, text, t)
        EventLogger.intent(text, result.domain, result.confidence, result.method)
        return result

    # ─── Reference resolution ───────────────────

    def _try_resolve_reference(self, t: str, original: str) -> Optional[RouteResult]:
        """Resolve "send it", "delete that event", "reschedule the meeting"."""

        # "send it" / "send that" / "send the draft"
        if re.search(r"\bsend\s+(it|that|the\s+(?:email|draft|message))\b", t):
            draft_id = self._state.get_field("last_draft_id")
            if draft_id:
                ref = self._state._latest_entity("recent_drafts")
                params = {
                    "to": ref.meta.get("to", "") if ref else "",
                    "subject": ref.title if ref else "",
                    "body": "",
                    "draft_id": draft_id,
                }
                return RouteResult(
                    domain="gmail", action="send", tool="gmail_send",
                    params=params, confidence=0.95, method="reference",
                    requires_llm_params=False, raw_input=original,
                    reference_entity=ref,
                )

        # "reschedule it" / "move that event"
        if re.search(r"\b(reschedule|move|shift|change\s+time)\b", t):
            event_id = self._state.get_field("last_event_id")
            if event_id:
                # Try to extract new time from the same input
                new_start = self._tp.parse(original)
                params = {
                    "event_id": event_id,
                    "start": new_start.isoformat() if new_start else "",
                }
                return RouteResult(
                    domain="calendar", action="update", tool="calendar_update",
                    params=params, confidence=0.88 if new_start else 0.70,
                    method="reference", requires_llm_params=not bool(new_start),
                    raw_input=original,
                )

        # "delete it" / "cancel that event"
        if re.search(r"\b(delete|cancel|remove)\b", t):
            entity = self._state.resolve_reference(t)
            if entity and entity.type == "event":
                return RouteResult(
                    domain="calendar", action="delete", tool="calendar_delete",
                    params={"event_id": entity.id}, confidence=0.90,
                    method="reference", requires_llm_params=False,
                    raw_input=original, reference_entity=entity,
                )

        # "reply to it" / "reply to that"
        if re.search(r"\breply\b", t):
            msg_id = self._state.get_field("last_message_id")
            if msg_id:
                return RouteResult(
                    domain="gmail", action="reply", tool="gmail_reply",
                    params={"message_id": msg_id, "body": ""},
                    confidence=0.85, method="reference",
                    requires_llm_params=True, raw_input=original,
                )

        return None

    # ─── Result builder ─────────────────────────

    def _build_result(self, action: str, score: float, original: str, t: str) -> RouteResult:
        """Build a RouteResult with extracted parameters for the given action."""

        domain, act = action.split("_", 1)

        tool_map = {
            "calendar_create": "calendar_create",
            "calendar_read":   "calendar_list",
            "calendar_update": "calendar_update",
            "calendar_delete": "calendar_delete",
            "gmail_read":      "gmail_inbox",
            "gmail_search":    "gmail_search",
            "gmail_draft":     "gmail_draft",
            "gmail_send":      "gmail_send",
            "gmail_reply":     "gmail_reply",
            "drive_list":      "drive_list",
            "drive_search":    "drive_search",
            "drive_read":      "drive_read",
            "drive_upload":    "drive_upload",
            "drive_create":    "drive_create_doc",
        }
        tool = tool_map.get(action, action)

        # Extract params based on action
        params = {}
        requires_llm = True

        if action == "calendar_create":
            params, requires_llm = self._extract_calendar_create_params(original, t)

        elif action == "calendar_read":
            params = self._extract_calendar_read_params(t)
            requires_llm = False

        elif action == "gmail_read":
            params = {"max_results": 10, "unread_only": "unread" in t}
            requires_llm = False

        elif action == "gmail_search":
            query = self._extract_search_query(t, ["find email", "search email", "email from", "email about", "emails from"])
            params = {"query": query or original}
            requires_llm = not bool(query)

        elif action == "drive_search":
            query = self._extract_search_query(t, ["find file", "search drive", "find in drive", "look for", "find my", "find document"])
            params = {"query": query or original}
            requires_llm = not bool(query)

        elif action == "drive_list":
            params = {"folder_id": "root"}
            requires_llm = False

        return RouteResult(
            domain=domain,
            action=act,
            tool=tool,
            params=params,
            confidence=min(score + 0.15, 1.0),  # bump confidence for matched actions
            method="keyword",
            requires_llm_params=requires_llm,
            raw_input=original,
        )

    # ─── Parameter extractors ───────────────────

    def _extract_calendar_create_params(self, original: str, t: str):
        """
        Extract title, start, duration from calendar creation input.
        "block 4 to 8 for chem" → title="Chem", start=today 4pm, duration=240
        "schedule physics at 3pm for 2 hours" → title="Physics", start=3pm, duration=120
        """
        params = {}

        # Try range extraction first: "4 to 8", "10am-12pm"
        start_dt, end_dt = TimeParser.parse_range(original)
        if start_dt:
            params["start"] = TimeParser.format_iso(start_dt)
            if end_dt:
                params["end"] = TimeParser.format_iso(end_dt)
                params["duration_minutes"] = int((end_dt - start_dt).total_seconds() / 60)
        else:
            # Single time
            start_dt = TimeParser.parse(original)
            if start_dt:
                params["start"] = TimeParser.format_iso(start_dt)

        # Duration extraction
        if "duration_minutes" not in params:
            dur = TimeParser.duration_minutes(original)
            if dur:
                params["duration_minutes"] = dur

        # Title extraction — everything after "for" or the subject keyword
        title = self._extract_event_title(t)
        if title:
            params["title"] = title

        requires_llm = not bool(params.get("title")) or not bool(params.get("start"))
        return params, requires_llm

    def _extract_event_title(self, t: str) -> str:
        """Extract event title from natural language."""
        # "for X" pattern
        m = re.search(r"\bfor\s+([a-zA-Z][a-zA-Z\s]{1,40}?)(?:\s+(?:at|from|until|to|\d).*)?$", t)
        if m:
            return m.group(1).strip().title()

        # "study X" / "study session for X"
        m = re.search(r"\bstudy\s+(?:session\s+(?:for\s+)?)?([a-zA-Z][a-zA-Z\s]{1,30}?)(?:\s+(?:at|from|\d).*)?$", t)
        if m:
            return m.group(1).strip().title()

        # "X meeting" / "X session"
        m = re.search(r"\b([a-zA-Z][a-zA-Z\s]{1,20}?)\s+(?:meeting|session|class|lecture|tutorial)\b", t)
        if m:
            return m.group(0).strip().title()

        return ""

    def _extract_calendar_read_params(self, t: str) -> dict:
        params = {"days_ahead": 7}
        if "today" in t:
            params["days_ahead"] = 1
        elif "tomorrow" in t:
            params["days_ahead"] = 2
        elif "week" in t:
            params["days_ahead"] = 7
        elif "month" in t:
            params["days_ahead"] = 30
        return params

    def _extract_search_query(self, t: str, strip_phrases: list) -> str:
        """Strip command words to get the actual search query."""
        result = t
        for phrase in strip_phrases:
            result = result.replace(phrase, "").strip()
        # Clean up
        result = re.sub(r"^\s*(a|an|the|some|my)\s+", "", result).strip()
        return result if len(result) > 2 else ""

    # ─── Scoring ────────────────────────────────

    @staticmethod
    def _score(text: str, signals: list) -> float:
        """
        Score text against a list of signal phrases.
        Exact phrase match > word-level partial match.
        Returns 0.0–1.0.
        """
        best = 0.0
        for sig in signals:
            if sig in text:
                # Longer matches score higher
                score = min(0.5 + len(sig) / 60, 1.0)
                best = max(best, score)

        # Word-level fallback
        if best < 0.3:
            words = set(text.split())
            for sig in signals:
                sig_words = set(sig.split())
                overlap = len(words & sig_words)
                if overlap > 0:
                    score = overlap / len(sig_words) * 0.4
                    best = max(best, score)

        return best
