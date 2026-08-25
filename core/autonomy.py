"""
JARVIS Autonomy Gate — Production v2
Tool-driven classification. Deterministic. No LLM.

Gate checks tool names directly — not intent_type strings.
This eliminates misclassification from LLM intent labeling.
"""

from enum import Enum
from config.settings import AUTONOMY
from core.logger import get_logger, EventLogger

log = get_logger("autonomy")


class AutonomyLevel(str, Enum):
    EXECUTE    = "execute"     # Run immediately
    ADVISE     = "advise"      # Show draft, await go-ahead
    APPROVE    = "approve"     # Hard stop, explicit confirm required
    BACKGROUND = "background"  # Silent, notify on completion


class GateDecision:
    def __init__(self, level: AutonomyLevel, reason: str, can_proceed: bool, requires_input: bool = False):
        self.level = level
        self.reason = reason
        self.can_proceed = can_proceed
        self.requires_input = requires_input

    def __repr__(self):
        return f"GateDecision(level={self.level}, can_proceed={self.can_proceed})"


# Hard-coded tool classifications — authoritative, not config-dependent
# Any tool not listed defaults to EXECUTE
_APPROVE_TOOLS = {
    "gmail_send",
    "calendar_delete",
    "drive_download",
    "run_command",
    "delete_file",
}

_ADVISE_TOOLS = {
    "calendar_create",
    "calendar_update",
    "gmail_draft",
    "gmail_reply",
    "drive_create_doc",
    "drive_upload",
    "write_file",
}

_EXECUTE_TOOLS = {
    # Read-only, never destructive
    "calendar_list", "calendar_today", "calendar_free_slots",
    "gmail_inbox", "gmail_search", "gmail_read", "gmail_unread_count",
    "gmail_archive", "gmail_mark_read",
    "drive_list", "drive_search", "drive_read", "drive_storage", "drive_create_folder",
    "read_file", "list_directory", "search_files", "web_search",
    "get_time", "get_system_info",
    "create_note", "read_notes", "set_reminder",
    "save_to_memory",
    "calendar_study_block",  # Creates but low-risk, fast to undo
}


class AutonomyGate:
    def __init__(self):
        self._execute_threshold = AUTONOMY["execute_threshold"]

    def evaluate(self, parsed: dict) -> GateDecision:
        """
        Evaluate based on tool names, not intent strings.
        Tool-level classification is deterministic and unambiguous.
        """
        tool_calls = parsed.get("tool_calls", [])
        confidence = float(parsed.get("confidence", 0.5))

        if not tool_calls:
            # Pure chat / answer — always execute
            return GateDecision(AutonomyLevel.EXECUTE, "No tool calls — pure response.", True)

        # Check every tool call — most restrictive wins
        highest_level = AutonomyLevel.EXECUTE
        blocking_tool = ""

        for tc in tool_calls:
            tool = tc.get("tool", "")
            level = self._classify_tool(tool)

            if level == AutonomyLevel.APPROVE:
                EventLogger.tool_call(tool, tc.get("params", {}), "gated:approve")
                return GateDecision(
                    AutonomyLevel.APPROVE,
                    f"'{tool}' is irreversible — explicit approval required.",
                    can_proceed=False,
                    requires_input=True,
                )

            if level == AutonomyLevel.ADVISE:
                highest_level = AutonomyLevel.ADVISE
                blocking_tool = tool

        if highest_level == AutonomyLevel.ADVISE:
            return GateDecision(
                AutonomyLevel.ADVISE,
                f"'{blocking_tool}' creates/modifies — review before executing.",
                can_proceed=False,
                requires_input=True,
            )

        # All tools are EXECUTE-safe
        # Still require confidence threshold
        if confidence < self._execute_threshold:
            return GateDecision(
                AutonomyLevel.ADVISE,
                f"Low confidence ({confidence:.0%}) — showing for review.",
                can_proceed=False,
                requires_input=True,
            )

        return GateDecision(AutonomyLevel.EXECUTE, "All tools are read/safe operations.", True)

    @staticmethod
    def _classify_tool(tool: str) -> AutonomyLevel:
        if tool in _APPROVE_TOOLS:
            return AutonomyLevel.APPROVE
        if tool in _ADVISE_TOOLS:
            return AutonomyLevel.ADVISE
        return AutonomyLevel.EXECUTE
