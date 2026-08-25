"""
JARVIS Autonomy Gate
Determines action level without a second LLM call.
Decision is made purely from the structured JSON the brain produced.
"""

from enum import Enum
from typing import Optional
from config.settings import AUTONOMY


class AutonomyLevel(str, Enum):
    EXECUTE = "execute"       # Run immediately, no friction
    ADVISE = "advise"         # Show draft, wait for explicit go-ahead
    APPROVE = "approve"       # Hard stop — one-tap confirm required
    BACKGROUND = "background" # Silent execution, notify when done


class GateDecision:
    def __init__(
        self,
        level: AutonomyLevel,
        reason: str,
        can_proceed: bool,
        requires_input: bool = False,
    ):
        self.level = level
        self.reason = reason
        self.can_proceed = can_proceed
        self.requires_input = requires_input

    def __repr__(self):
        return f"GateDecision(level={self.level}, can_proceed={self.can_proceed})"


class AutonomyGate:
    def __init__(self):
        self.cfg = AUTONOMY
        self._execute_threshold = self.cfg["execute_threshold"]
        self._task_levels = self.cfg["task_levels"]

    def evaluate(self, brain_response: dict) -> GateDecision:
        """
        Evaluate the brain's response and decide the autonomy level.
        No LLM call — pure logic on the structured response.
        """
        intent_type = brain_response.get("intent_type", "answer")
        confidence = float(brain_response.get("confidence", 0.5))
        suggested_level = brain_response.get("autonomy_level", "execute")
        tool_calls = brain_response.get("tool_calls", [])

        # 1. Override: any tool call in the approve list → hard stop
        for tc in tool_calls:
            tool_name = tc.get("tool", "")
            if tool_name in self.cfg["task_levels"]["require_approval"]:
                return GateDecision(
                    level=AutonomyLevel.APPROVE,
                    reason=f"Tool '{tool_name}' requires explicit approval.",
                    can_proceed=False,
                    requires_input=True,
                )

        # 2. Intent type lookup
        if intent_type in self.cfg["task_levels"]["auto_execute"]:
            if confidence >= self._execute_threshold:
                return GateDecision(
                    level=AutonomyLevel.EXECUTE,
                    reason="Routine task, high confidence — executing.",
                    can_proceed=True,
                )
            else:
                return GateDecision(
                    level=AutonomyLevel.ADVISE,
                    reason=f"Low confidence ({confidence:.0%}) — showing draft.",
                    can_proceed=False,
                    requires_input=True,
                )

        # 3. Advise-level tasks
        if intent_type in self.cfg["task_levels"]["advise"]:
            return GateDecision(
                level=AutonomyLevel.ADVISE,
                reason="Complex task — review before proceeding.",
                can_proceed=False,
                requires_input=True,
            )

        # 4. Respect brain's suggestion if within policy
        if suggested_level == "execute" and confidence >= self._execute_threshold:
            return GateDecision(
                level=AutonomyLevel.EXECUTE,
                reason="Brain assessed as safe to execute.",
                can_proceed=True,
            )

        if suggested_level == "background":
            return GateDecision(
                level=AutonomyLevel.BACKGROUND,
                reason="Running in background.",
                can_proceed=True,
            )

        # 5. Default to advise for anything ambiguous
        return GateDecision(
            level=AutonomyLevel.ADVISE,
            reason="Ambiguous task — showing result for review.",
            can_proceed=False,
            requires_input=True,
        )

    def format_approval_prompt(self, brain_response: dict, decision: GateDecision) -> str:
        """Format the approval request shown to user."""
        tool_calls = brain_response.get("tool_calls", [])
        actions = [f"  • {tc['tool']}({tc.get('params', {})})" for tc in tool_calls]
        actions_str = "\n".join(actions) if actions else "  • (no tool calls)"

        return (
            f"\n[APPROVAL REQUIRED]\n"
            f"Reason: {decision.reason}\n"
            f"Actions to execute:\n{actions_str}\n"
            f"\nProceed? [y/n]: "
        )

    def format_advise_prompt(self, brain_response: dict, decision: GateDecision) -> str:
        """Format the advice prompt shown to user."""
        return (
            f"\n[AWAITING GO-AHEAD]\n"
            f"{decision.reason}\n"
            f"Execute this? [y/n/edit]: "
        )
