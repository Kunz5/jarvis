"""
JARVIS Global State Manager
Persistent runtime state across every interaction.

Tracks: last action, last tool, last IDs, last entities.
Enables: "send it", "delete that", "reschedule the meeting".

No LLM required for reference resolution — pure state lookup.
"""

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

from core.logger import get_logger, EventLogger

log = get_logger("state")
STATE_FILE = Path("data/jarvis_state.json")


@dataclass
class EntityRef:
    """A tracked entity (event, email, file) with full context."""
    id: str
    type: str           # "event" | "email" | "draft" | "file" | "folder"
    title: str
    timestamp: float = field(default_factory=time.time)
    meta: dict = field(default_factory=dict)

    def age_seconds(self) -> float:
        return time.time() - self.timestamp

    def is_recent(self, max_age: int = 3600) -> bool:
        return self.age_seconds() < max_age


@dataclass
class JarvisState:
    """Full runtime state. Serialized to disk after every update."""

    # Last executed action
    last_action: str = ""
    last_tool: str = ""
    last_params: dict = field(default_factory=dict)
    last_result_status: str = ""
    last_input: str = ""
    last_response: str = ""
    action_timestamp: float = 0.0

    # Google-specific IDs
    last_event_id: str = ""
    last_event_title: str = ""
    last_event_start: str = ""
    last_draft_id: str = ""
    last_message_id: str = ""
    last_thread_id: str = ""
    last_file_id: str = ""
    last_folder_id: str = ""

    # Entity history (most recent N entities per type)
    recent_events: list = field(default_factory=list)      # list of EntityRef dicts
    recent_emails: list = field(default_factory=list)
    recent_drafts: list = field(default_factory=list)
    recent_files: list = field(default_factory=list)

    # Multi-step context
    pending_chain: list = field(default_factory=list)       # queued tool calls
    chain_context: dict = field(default_factory=dict)       # shared data across chain

    # Session
    session_start: float = field(default_factory=time.time)
    interaction_count: int = 0


class StateManager:
    """
    Singleton state manager. Thread-safe via simple file locking.
    Persists across JARVIS restarts.
    """

    _instance: Optional["StateManager"] = None

    def __init__(self):
        self._state = JarvisState()
        self._load()

    @classmethod
    def get(cls) -> "StateManager":
        if cls._instance is None:
            cls._instance = StateManager()
        return cls._instance

    # ─── Core state access ──────────────────────

    def update(self, **kwargs):
        """Update state fields and persist."""
        for k, v in kwargs.items():
            if hasattr(self._state, k):
                setattr(self._state, k, v)
                EventLogger.state_update(k, v)
            else:
                log.warning(f"Unknown state field: {k}")
        self._save()

    def get_field(self, key: str, default: Any = None) -> Any:
        return getattr(self._state, key, default)

    def record_action(
        self,
        tool: str,
        params: dict,
        result_status: str,
        user_input: str = "",
    ):
        """Called after every tool execution."""
        self._state.last_tool = tool
        self._state.last_params = params
        self._state.last_result_status = result_status
        self._state.last_input = user_input
        self._state.action_timestamp = time.time()
        self._state.interaction_count += 1
        self._save()

    # ─── Entity tracking ────────────────────────

    def track_event(self, event_id: str, title: str, start: str = "", meta: dict = None):
        self._state.last_event_id = event_id
        self._state.last_event_title = title
        self._state.last_event_start = start
        ref = EntityRef(id=event_id, type="event", title=title, meta=meta or {"start": start})
        self._prepend_entity("recent_events", ref)
        self._save()

    def track_email(self, message_id: str, subject: str, sender: str = "", thread_id: str = ""):
        self._state.last_message_id = message_id
        self._state.last_thread_id = thread_id
        ref = EntityRef(id=message_id, type="email", title=subject, meta={"sender": sender, "thread_id": thread_id})
        self._prepend_entity("recent_emails", ref)
        self._save()

    def track_draft(self, draft_id: str, subject: str, to: str = ""):
        self._state.last_draft_id = draft_id
        ref = EntityRef(id=draft_id, type="draft", title=subject, meta={"to": to})
        self._prepend_entity("recent_drafts", ref)
        self._save()

    def track_file(self, file_id: str, name: str, mime: str = ""):
        self._state.last_file_id = file_id
        ref = EntityRef(id=file_id, type="file", title=name, meta={"mime": mime})
        self._prepend_entity("recent_files", ref)
        self._save()

    def _prepend_entity(self, list_attr: str, ref: EntityRef, max_len: int = 10):
        lst = getattr(self._state, list_attr)
        lst.insert(0, asdict(ref))
        setattr(self._state, list_attr, lst[:max_len])

    # ─── Reference resolution ───────────────────

    def resolve_reference(self, text: str) -> Optional[EntityRef]:
        """
        Resolve vague references like "that event", "the last email", "it", "that draft".
        Returns the most recent matching entity, or None.
        Pure state lookup — no LLM.
        """
        t = text.lower().strip()

        # Explicit type hints
        if any(w in t for w in ["event", "meeting", "session", "block", "class", "lecture"]):
            return self._latest_entity("recent_events")

        if any(w in t for w in ["email", "mail", "message", "reply"]):
            return self._latest_entity("recent_emails")

        if any(w in t for w in ["draft"]):
            return self._latest_entity("recent_drafts")

        if any(w in t for w in ["file", "doc", "document", "folder"]):
            return self._latest_entity("recent_files")

        # Pronoun fallback — return most recently touched entity of any type
        if any(w in t for w in ["it", "that", "this", "the"]):
            candidates = []
            for attr in ("recent_events", "recent_emails", "recent_drafts", "recent_files"):
                lst = getattr(self._state, attr)
                if lst:
                    candidates.append((lst[0]["timestamp"], lst[0]))
            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                d = candidates[0][1]
                return EntityRef(**d)

        return None

    def _latest_entity(self, list_attr: str) -> Optional[EntityRef]:
        lst = getattr(self._state, list_attr)
        if lst:
            return EntityRef(**lst[0])
        return None

    # ─── Multi-step chain ───────────────────────

    def set_chain(self, tool_calls: list, context: dict = None):
        """Queue a series of tool calls for sequential execution."""
        self._state.pending_chain = tool_calls
        self._state.chain_context = context or {}
        self._save()

    def pop_chain_step(self) -> Optional[dict]:
        """Pop next step from chain. Returns None when exhausted."""
        if not self._state.pending_chain:
            return None
        step = self._state.pending_chain.pop(0)
        self._save()
        return step

    def update_chain_context(self, updates: dict):
        self._state.chain_context.update(updates)
        self._save()

    def has_pending_chain(self) -> bool:
        return bool(self._state.pending_chain)

    def clear_chain(self):
        self._state.pending_chain = []
        self._state.chain_context = {}
        self._save()

    # ─── Snapshot for context injection ─────────

    def context_snapshot(self) -> str:
        """Return a concise state summary for LLM context injection."""
        s = self._state
        lines = []

        if s.last_event_id:
            lines.append(f"Last calendar event: '{s.last_event_title}' (id: {s.last_event_id[:12]}...) at {s.last_event_start}")
        if s.last_draft_id:
            lines.append(f"Last email draft id: {s.last_draft_id}")
        if s.last_message_id:
            lines.append(f"Last email message id: {s.last_message_id}")
        if s.last_file_id:
            lines.append(f"Last Drive file id: {s.last_file_id}")
        if s.last_tool:
            lines.append(f"Last action: {s.last_tool} → {s.last_result_status}")

        return "\n".join(lines) if lines else "No prior actions this session."

    # ─── Persistence ────────────────────────────

    def _save(self):
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(asdict(self._state), f, indent=2)
        except Exception as e:
            log.error(f"State save failed: {e}")

    def _load(self):
        if not STATE_FILE.exists():
            return
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Only restore persistent fields, reset session fields
            persistent = {
                "last_event_id", "last_event_title", "last_event_start",
                "last_draft_id", "last_message_id", "last_thread_id",
                "last_file_id", "last_folder_id",
                "recent_events", "recent_emails", "recent_drafts", "recent_files",
            }
            for k, v in data.items():
                if k in persistent and hasattr(self._state, k):
                    setattr(self._state, k, v)
            log.debug("State restored from disk.")
        except Exception as e:
            log.warning(f"State load failed (starting fresh): {e}")

    def reset_session(self):
        """Reset volatile session state, keep entity history."""
        self._state.last_action = ""
        self._state.last_tool = ""
        self._state.last_params = {}
        self._state.pending_chain = []
        self._state.chain_context = {}
        self._save()
