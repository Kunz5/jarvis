"""
JARVIS Intent Router — v3.1
Deterministic pre-LLM classification layer.

Extended for natural conversational patterns:
  "email sir saying i wont come"        → gmail_send, requires_llm_params=True
  "block 4 to 6 for physics"            → calendar_create, params extracted
  "check my emails"                     → gmail_inbox
  "send it"                             → gmail_send (reference resolution)
  "reschedule the meeting to 5pm"       → calendar_update

The router classifies domain + action fast.
The LLM Structuring Layer then fills params intelligently.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

from core.logger import get_logger, EventLogger
from core.time_parser import TimeParser
from core.state_manager import StateManager
from core.input_polisher import EmailParser

log = get_logger("intent_router")

ROUTER_CONFIDENCE_THRESHOLD = 0.80


@dataclass
class RouteResult:
    domain: str
    action: str
    tool: str
    params: dict
    confidence: float
    method: str
    requires_llm_params: bool
    raw_input: str
    reference_entity: Optional[object] = None


# ─────────────────────────────────────────────
# Domain signal tables — extended for natural language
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
    "change time", "move it to", "push it to",
]
CALENDAR_DELETE = [
    "cancel event", "delete event", "remove event", "cancel meeting",
    "remove from calendar",
]

# Extended — catches "email X saying Y", "message X that Y", "tell X that"
GMAIL_SEND = [
    "send email", "send it", "send the email", "send the draft",
    "send that", "send the message", "send mail",
    "email saying", "email him saying", "email her saying",
    "email them saying", "email sir saying", "email ma'am saying",
    "message saying", "write to", "drop an email",
]
GMAIL_DRAFT = [
    "draft email", "write email", "compose email", "write a message",
    "prepare email", "draft a",
]
GMAIL_READ = [
    "check email", "read email", "show inbox", "my emails",
    "unread", "latest email", "new emails", "any emails",
    "what emails", "check inbox", "open inbox",
]
GMAIL_SEARCH = [
    "find email", "search email", "email from", "email about",
    "emails from", "any mail from",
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
DRIVE_UPLOAD = ["upload", "upload to drive", "save to drive"]
DRIVE_CREATE = [
    "create doc", "new doc", "create document", "new document",
    "create folder", "new folder",
]

# Natural email patterns — "email X" where X is a name/address
# These are handled specially in _detect_natural_email()
NATURAL_EMAIL_PATTERNS = [
    r'\bemail\s+\S+\s+(?:saying|that|about|with|to\s+say)',  # "email John saying"
    r'\bsend\s+\S+\s+(?:a\s+)?(?:message|mail|email)',         # "send John a message"
    r'\blet\s+\S+\s+know\b',                                   # "let John know"
    r'\btell\s+\S+\s+(?:that|about)',                          # "tell John that"
    r'\bwrite\s+(?:to\s+)?\S+@\S+',                           # "write to x@y.com"
    r'\b(?:message|mail|email)\s+[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}',  # "email x@y.com"
]


class IntentRouter:

    def __init__(self):
        self._state = StateManager.get()
        self._tp = TimeParser()

    def route(self, user_input: str) -> Optional[RouteResult]:
        text = user_input.strip()
        t = text.lower()

        # 1. Reference resolution ("send it", "delete that")
        ref = self._try_resolve_reference(t, text)
        if ref and ref.confidence >= ROUTER_CONFIDENCE_THRESHOLD:
            EventLogger.intent(text, ref.domain, ref.confidence, ref.method)
            return ref

        # 2. Natural email detection (before keyword scoring)
        natural_email = self._detect_natural_email(t, text)
        if natural_email:
            EventLogger.intent(text, "gmail", natural_email.confidence, natural_email.method)
            return natural_email

        # 3. Keyword domain scoring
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
            EventLogger.intent(text, "chat", best_score, "no_match")
            return None

        result = self._build_result(best_action, best_score, text, t)
        EventLogger.intent(text, result.domain, result.confidence, result.method)
        return result

    # ── Natural email detection ──────────────────────────────────────────

    def _detect_natural_email(self, t: str, original: str) -> Optional[RouteResult]:
        """
        Detect natural email commands that don't use explicit "send email" phrasing.
        Examples:
          "email sir saying i wont come tomorrow"
          "email reshmanarang@gmail.com that the meeting is postponed"
          "tell john@work.com I'll be late"
        """
        for pattern in NATURAL_EMAIL_PATTERNS:
            if re.search(pattern, t, re.IGNORECASE):
                # Extract whatever params we can — LLM structuring will handle the rest
                params = EmailParser.parse(original)
                return RouteResult(
                    domain="gmail",
                    action="send",
                    tool="gmail_send",
                    params=params,
                    confidence=0.82,
                    method="natural_email",
                    requires_llm_params=True,  # Always let LLM structure the body
                    raw_input=original,
                )

        # Catch "email X" where X contains an @ sign (direct address)
        m = re.search(r'\bemail\s+([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})', t)
        if m:
            params = EmailParser.parse(original)
            if not params.get("to"):
                params["to"] = m.group(1)
            return RouteResult(
                domain="gmail",
                action="send",
                tool="gmail_send",
                params=params,
                confidence=0.88,
                method="natural_email",
                requires_llm_params=True,
                raw_input=original,
            )

        return None

    # ── Reference resolution ─────────────────────────────────────────────

    def _try_resolve_reference(self, t: str, original: str) -> Optional[RouteResult]:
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

        # "reschedule it" / "move that event to X"
        if re.search(r"\b(reschedule|move|shift|change\s+time|push\s+(?:it|back|forward))\b", t):
            event_id = self._state.get_field("last_event_id")
            if event_id:
                new_start = self._tp.parse(original)
                params = {"event_id": event_id, "start": new_start.isoformat() if new_start else ""}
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

        # "reply to it" / "reply to that email"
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

    # ── Result builder ───────────────────────────────────────────────────

    def _build_result(self, action: str, score: float, original: str, t: str) -> RouteResult:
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
        domain = action.split("_")[0]
        tool = tool_map.get(action, action)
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
        elif action == "gmail_send":
            params = EmailParser.parse(original)
            requires_llm = not EmailParser.is_complete(params)
        elif action == "gmail_draft":
            params = EmailParser.parse(original)
            requires_llm = not EmailParser.is_complete(params)
        elif action == "gmail_reply":
            params = {
                "message_id": self._state.get_field("last_message_id") or "",
                "body": self._extract_reply_body(original),
            }
            requires_llm = not bool(params["body"])
        elif action == "gmail_search":
            query = self._strip_command(t, ["find email", "search email", "email from", "email about", "emails from"])
            params = {"query": query or original}
            requires_llm = not bool(query)
        elif action == "drive_search":
            query = self._strip_command(t, ["find file", "search drive", "find in drive", "look for", "find my", "find document"])
            params = {"query": query or original}
            requires_llm = not bool(query)
        elif action == "drive_list":
            params = {"folder_id": "root"}
            requires_llm = False

        action_name = action.split("_", 1)[1] if "_" in action else action
        return RouteResult(
            domain=domain, action=action_name, tool=tool, params=params,
            confidence=min(score + 0.15, 1.0), method="keyword",
            requires_llm_params=requires_llm, raw_input=original,
        )

    # ── Param extractors ─────────────────────────────────────────────────

    def _extract_calendar_create_params(self, original: str, t: str):
        params = {}
        start_dt, end_dt = TimeParser.parse_range(original)
        if start_dt:
            params["start"] = TimeParser.format_iso(start_dt)
            if end_dt:
                params["end"] = TimeParser.format_iso(end_dt)
                params["duration_minutes"] = int((end_dt - start_dt).total_seconds() / 60)
        else:
            start_dt = TimeParser.parse(original)
            if start_dt:
                params["start"] = TimeParser.format_iso(start_dt)

        if "duration_minutes" not in params:
            dur = TimeParser.duration_minutes(original)
            if dur:
                params["duration_minutes"] = dur

        title = self._extract_event_title(t)
        if title:
            params["title"] = title

        requires_llm = not bool(params.get("title")) or not bool(params.get("start"))
        return params, requires_llm

    def _extract_event_title(self, t: str) -> str:
        m = re.search(r"\bfor\s+([a-zA-Z][a-zA-Z\s]{1,40}?)(?:\s+(?:at|from|until|to|\d).*)?$", t)
        if m:
            return m.group(1).strip().title()
        m = re.search(r"\bstudy\s+(?:session\s+(?:for\s+)?)?([a-zA-Z][a-zA-Z\s]{1,30}?)(?:\s+(?:at|from|\d).*)?$", t)
        if m:
            return m.group(1).strip().title()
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

    def _strip_command(self, t: str, phrases: list) -> str:
        result = t
        for phrase in phrases:
            result = result.replace(phrase, "").strip()
        result = re.sub(r"^\s*(a|an|the|some|my)\s+", "", result).strip()
        return result if len(result) > 2 else ""

    def _extract_reply_body(self, original: str) -> str:
        m = re.search(r'(?:saying|with|body|message)[:\s]+["\']?(.+?)["\']?\s*$', original, re.IGNORECASE | re.DOTALL)
        if m:
            return m.group(1).strip().strip("\"'")
        m = re.search(r'\breply(?:\s+to\s+\S+)?\s+(.+)', original, re.IGNORECASE | re.DOTALL)
        if m:
            body = m.group(1).strip()
            if len(body) > 5:
                return body
        return ""

    # ── Scoring ──────────────────────────────────────────────────────────

    @staticmethod
    def _score(text: str, signals: list) -> float:
        best = 0.0
        for sig in signals:
            if sig in text:
                score = min(0.5 + len(sig) / 60, 1.0)
                best = max(best, score)

        if best < 0.3:
            words = set(text.split())
            for sig in signals:
                sig_words = set(sig.split())
                overlap = len(words & sig_words)
                if overlap > 0:
                    score = overlap / len(sig_words) * 0.4
                    best = max(best, score)

        return best
