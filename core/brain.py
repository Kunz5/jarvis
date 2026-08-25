"""
JARVIS Brain — v3.2 (Speed-optimized)

Changes from v3.1:
- Single LLM call per request (structuring merged into main call)
- Structuring layer only fires when params are genuinely incomplete
- Memory embedding skipped when collections are empty (avoids cold-start cost)
- Groq primary throughout
"""

import asyncio
import re
from dataclasses import dataclass, field
from typing import Optional

from core.llm import LLMProvider, LLMResult
from core.autonomy import AutonomyGate, AutonomyLevel, GateDecision
from core.context import ContextBuilder
from core.intent_router import IntentRouter, RouteResult, ROUTER_CONFIDENCE_THRESHOLD
from core.state_manager import StateManager
from core.json_parser import parse_llm_json
from core.tool_output import standardize, is_success, get_message
from core.logger import get_logger, EventLogger
from core.input_polisher import polish_punctuation
from core.llm_structuring import LLMStructuringLayer
from memory.store import MemorySystem
from tools.registry import ToolRegistry

log = get_logger("brain")
MAX_TOOL_RETRIES = 2


@dataclass
class BrainResponse:
    raw: dict
    gate_decision: GateDecision
    tool_results: list = field(default_factory=list)
    final_response: str = ""
    intent_type: str = "chat"
    confidence: float = 0.5
    autonomy_level: AutonomyLevel = AutonomyLevel.EXECUTE
    tool_calls: list = field(default_factory=list)
    memory_saves: list = field(default_factory=list)
    proactive_insight: str = ""
    follow_up: str = ""
    routed_deterministically: bool = False
    llm_used: bool = False

    @classmethod
    def from_parsed(cls, parsed: dict, gate: GateDecision, **kwargs) -> "BrainResponse":
        return cls(
            raw=parsed,
            gate_decision=gate,
            intent_type=parsed.get("intent_type", "chat"),
            confidence=float(parsed.get("confidence", 0.5)),
            autonomy_level=gate.level,
            tool_calls=parsed.get("tool_calls", []),
            memory_saves=parsed.get("memory_save", []),
            proactive_insight=parsed.get("proactive_insight", ""),
            follow_up=parsed.get("follow_up", ""),
            **kwargs,
        )


class Brain:
    def __init__(self):
        self.llm = LLMProvider()
        self.gate = AutonomyGate()
        self.memory = MemorySystem()
        self.context_builder: Optional[ContextBuilder] = None
        self.tools = ToolRegistry()
        self.router = IntentRouter()
        self.state = StateManager.get()
        self.structuring: Optional[LLMStructuringLayer] = None
        self._ready = False

    async def initialize(self):
        await self.memory.initialize()
        self.context_builder = ContextBuilder(self.memory)
        self.structuring = LLMStructuringLayer(self.llm)
        self._ready = True
        log.info("Brain initialized.")

    # ─────────────────────────────────────────────
    # MAIN THINK LOOP
    # ─────────────────────────────────────────────

    async def think(self, user_input: str, force_execute: bool = False) -> BrainResponse:
        if not self._ready:
            raise RuntimeError("Brain not initialized.")

        # Step 0: Polish input (deterministic, instant)
        polished = polish_punctuation(user_input)
        self.state.update(last_input=polished)

        # Step 1: Deterministic router (instant — no LLM)
        route = self.router.route(polished)

        # Step 2: Single LLM call (or pure deterministic if router is confident)
        parsed, used_llm, routed = await self._build_parsed(polished, route)

        # Step 3: Tool guarantee — inject from router if LLM gave nothing
        if route and not parsed.get("tool_calls") and route.confidence >= ROUTER_CONFIDENCE_THRESHOLD:
            parsed = self._inject_tool_calls(parsed, route)

        # Step 4: Structuring — ONLY when params are genuinely incomplete
        # This is the key speed fix: no second LLM call if params are already complete
        parsed = await self._structure_if_needed(parsed, polished)

        # Step 5: Fill missing IDs from state
        parsed = self._complete_params_from_state(parsed)

        # Step 6: Autonomy gate (deterministic)
        gate_decision = self.gate.evaluate(parsed)

        # Step 7: Execute tools
        tool_results = []
        if gate_decision.can_proceed or force_execute:
            tool_results = await self._execute_with_retry(parsed.get("tool_calls", []), polished)
            self._update_state_from_results(parsed.get("tool_calls", []), tool_results)

        # Step 8: Memory (non-blocking write)
        self.memory.add_to_short_term("user", polished)
        self.memory.add_to_short_term("assistant", parsed.get("response", ""))
        if parsed.get("memory_save"):
            await self.memory.process_memory_saves(parsed["memory_save"])

        # Step 9: Final response
        final = self._build_final_response(parsed, tool_results)

        return BrainResponse.from_parsed(
            parsed, gate_decision,
            tool_results=tool_results,
            final_response=final,
            routed_deterministically=routed,
            llm_used=used_llm,
        )

    async def think_approved(self, brain_response: BrainResponse) -> BrainResponse:
        tool_results = await self._execute_with_retry(
            brain_response.tool_calls, brain_response.raw.get("response", "")
        )
        self._update_state_from_results(brain_response.tool_calls, tool_results)
        final = self._build_final_response(brain_response.raw, tool_results)
        brain_response.tool_results = tool_results
        brain_response.final_response = final
        brain_response.gate_decision.can_proceed = True
        return brain_response

    # ─────────────────────────────────────────────
    # STEP 2: SINGLE LLM CALL
    # ─────────────────────────────────────────────

    async def _build_parsed(
        self, user_input: str, route: Optional[RouteResult]
    ) -> tuple[dict, bool, bool]:
        """
        ONE LLM call per request.
        Fast path: router is confident + params complete → skip LLM entirely.
        Normal path: one Groq call with full context.
        """
        # Fast path — deterministic routing, no LLM needed
        if (
            route
            and route.confidence >= ROUTER_CONFIDENCE_THRESHOLD
            and not route.requires_llm_params
        ):
            return self._route_to_parsed(route, user_input), False, True

        # Single LLM call with full enriched context
        system_prompt = await self.context_builder.build_system_prompt(user_input)
        conversation_history = self.memory.get_short_term()
        complexity = self.context_builder.estimate_complexity(user_input)
        messages = self.context_builder.build_messages(system_prompt, conversation_history, user_input)

        llm_result: LLMResult = await self.llm.complete(messages, task_complexity=complexity)

        if llm_result.success:
            parsed = llm_result.parse()
            if route and not parsed.get("tool_calls") and route.params:
                parsed = self._inject_tool_calls(parsed, route)
            return parsed, True, False

        # LLM failed — router fallback
        if route:
            log.warning("LLM failed — using router fallback")
            parsed = self._route_to_parsed(route, user_input)
            parsed["response"] = f"Running {route.action} (LLM unavailable)."
            return parsed, False, True

        log.error("LLM and router both failed")
        return {
            "intent_type": "chat", "confidence": 0.0, "autonomy_level": "execute",
            "response": "I'm having trouble reaching the AI model. Is Groq configured? Check your GROQ_API_KEY in .env",
            "tool_calls": [], "memory_save": [],
        }, False, False

    # ─────────────────────────────────────────────
    # STEP 4: CONDITIONAL STRUCTURING
    # Only fires a second LLM call when truly needed
    # ─────────────────────────────────────────────

    async def _structure_if_needed(self, parsed: dict, user_input: str) -> dict:
        """
        Run the LLM structuring layer ONLY when params are incomplete.

        For email: skip if 'to' AND 'body' are already present.
        For calendar: skip if 'title' AND 'start' are already present.

        This prevents the double-LLM-call slowdown on every request.
        """
        for tc in parsed.get("tool_calls", []):
            tool = tc.get("tool", "")
            params = tc.get("params", {})

            # ── Email tools ────────────────────────────────────────────────
            if tool in ("gmail_send", "gmail_draft", "gmail_reply"):
                needs_to   = not params.get("to")
                needs_body = not params.get("body")

                if needs_to or needs_body:
                    # Params incomplete — call structuring layer
                    log.info(f"Email params incomplete (to={bool(params.get('to'))}, body={bool(params.get('body'))}) — structuring")
                    structured = await self.structuring.structure_email(user_input, partial_params=params)

                    if structured.pop("_recipient_is_name", False):
                        parsed["response"] = (
                            f"Drafted the email, but '{structured.get('to')}' "
                            f"doesn't look like a valid email address. Please provide the full address before sending."
                        )
                        parsed["autonomy_level"] = "advise"

                    tc["params"] = {**params, **structured}
                else:
                    # Params already complete — just append the sign-off to body
                    body = params.get("body", "")
                    if body and "Sent by J.A.R.V.I.S" not in body:
                        from core.llm_structuring import EMAIL_SIGNOFF
                        tc["params"]["body"] = body.rstrip() + EMAIL_SIGNOFF

                if tool == "gmail_send":
                    parsed["autonomy_level"] = "approve"

            # ── Calendar create ────────────────────────────────────────────
            elif tool == "calendar_create":
                needs_title = not params.get("title")
                needs_start = not params.get("start")

                if needs_title or needs_start:
                    # Params incomplete — call structuring layer
                    log.info(f"Calendar params incomplete (title={bool(params.get('title'))}, start={bool(params.get('start'))}) — structuring")
                    structured = await self.structuring.structure_calendar(user_input, partial_params=params)
                    tc["params"] = {**params, **structured}
                # else: params complete, skip — no second LLM call

        return parsed

    # ─────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────

    def _route_to_parsed(self, route: RouteResult, user_input: str) -> dict:
        return {
            "intent_type": route.domain,
            "confidence": route.confidence,
            "autonomy_level": self._autonomy_for_tool(route.tool),
            "response": "On it.",
            "tool_calls": [{"tool": route.tool, "params": route.params}],
            "memory_save": [], "proactive_insight": "", "follow_up": "",
        }

    def _autonomy_for_tool(self, tool: str) -> str:
        from config.settings import AUTONOMY
        if tool in AUTONOMY["task_levels"]["require_approval"]:
            return "approve"
        if tool in AUTONOMY["task_levels"]["advise"]:
            return "advise"
        return "execute"

    def _inject_tool_calls(self, parsed: dict, route: RouteResult) -> dict:
        parsed["tool_calls"] = [{"tool": route.tool, "params": route.params}]
        parsed["autonomy_level"] = self._autonomy_for_tool(route.tool)
        return parsed

    def _complete_params_from_state(self, parsed: dict) -> dict:
        for tc in parsed.get("tool_calls", []):
            tool = tc.get("tool", "")
            params = tc.get("params", {})

            if tool == "calendar_update" and not params.get("event_id"):
                eid = self.state.get_field("last_event_id")
                if eid:
                    params["event_id"] = eid

            if tool == "calendar_delete" and not params.get("event_id"):
                eid = self.state.get_field("last_event_id")
                if eid:
                    params["event_id"] = eid

            if tool == "gmail_send" and not params.get("draft_id") and not params.get("to"):
                did = self.state.get_field("last_draft_id")
                if did:
                    params["draft_id"] = did

            if tool == "gmail_reply" and not params.get("message_id"):
                mid = self.state.get_field("last_message_id")
                if mid:
                    params["message_id"] = mid

            if tool in ("drive_read", "drive_download") and not params.get("file_id"):
                fid = self.state.get_field("last_file_id")
                if fid:
                    params["file_id"] = fid

            tc["params"] = params
        return parsed

    # ─────────────────────────────────────────────
    # EXECUTION
    # ─────────────────────────────────────────────

    async def _execute_with_retry(self, tool_calls: list[dict], context: str) -> list[dict]:
        results = []
        for tc in tool_calls:
            tool_name = tc.get("tool", "")
            params = tc.get("params", {}).copy()
            result = None

            for attempt in range(MAX_TOOL_RETRIES):
                raw_result = await self.tools.execute(tool_name, params)
                result = standardize(raw_result)
                EventLogger.tool_call(tool_name, params, result["status"])
                if is_success(result):
                    break
                fixed = self._try_fix_params(tool_name, params, result, attempt)
                if fixed:
                    params = fixed
                else:
                    break

            results.append({"tool": tool_name, "params": params, "result": result})
        return results

    def _try_fix_params(self, tool: str, params: dict, result: dict, attempt: int) -> Optional[dict]:
        error = get_message(result).lower()
        fixed = params.copy()
        if "event_id" in error or "not found" in error:
            eid = self.state.get_field("last_event_id")
            if eid and fixed.get("event_id") != eid:
                fixed["event_id"] = eid
                return fixed
        if "missing" in error or "required" in error:
            return None
        if "authenticated" in error or "auth" in error:
            return None
        if attempt == 0:
            return fixed
        return None

    # ─────────────────────────────────────────────
    # STATE UPDATE
    # ─────────────────────────────────────────────

    def _update_state_from_results(self, tool_calls: list[dict], tool_results: list[dict]):
        for tc, tr in zip(tool_calls, tool_results):
            tool = tc.get("tool", "")
            result = tr.get("result", {})
            message = get_message(result)
            if not is_success(result):
                continue

            if tool == "calendar_create":
                m = re.search(r"id:\s*([a-zA-Z0-9_\-]+)", message)
                if m:
                    self.state.track_event(m.group(1), tc.get("params", {}).get("title", ""), tc.get("params", {}).get("start", ""))

            elif tool == "calendar_list":
                ids = re.findall(r"\[id:\s*([a-zA-Z0-9_\-]+)", message)
                titles = re.findall(r"•\s+([^\n—]+?)\s+—", message)
                for eid, title in zip(ids, titles):
                    self.state.track_event(eid, title.strip())

            elif tool == "gmail_draft":
                m = re.search(r"Draft ID:\s*([a-zA-Z0-9_\-]+)", message)
                if m:
                    self.state.track_draft(m.group(1), tc.get("params", {}).get("subject", ""), tc.get("params", {}).get("to", ""))

            elif tool in ("gmail_inbox", "gmail_search"):
                ids = re.findall(r"id:\s*([a-zA-Z0-9_\-]+)", message)
                subjects = re.findall(r"\]\s+[^:]+:\s+([^\n]+)", message)
                for mid, subj in zip(ids, subjects):
                    self.state.track_email(mid, subj.strip())

            elif tool == "gmail_read":
                mid = tc.get("params", {}).get("message_id", "")
                if mid:
                    self.state.track_email(mid, "")

            elif tool in ("drive_list", "drive_search"):
                ids = re.findall(r"id:\s*([a-zA-Z0-9_\-]+)", message)
                names = re.findall(r"[📁📝📊📋📄📎]\s+([^\[]+?)\s+\[", message)
                for fid, fname in zip(ids, names):
                    self.state.track_file(fid, fname.strip())

            elif tool == "drive_create_doc":
                m = re.search(r"ID:\s*([a-zA-Z0-9_\-]+)", message)
                if m:
                    self.state.track_file(m.group(1), tc.get("params", {}).get("title", ""))

            self.state.record_action(tool, tc.get("params", {}), result["status"])

    # ─────────────────────────────────────────────
    # RESPONSE BUILDER
    # ─────────────────────────────────────────────

    def _build_final_response(self, parsed: dict, tool_results: list) -> str:
        response = parsed.get("response", "")
        if tool_results:
            outputs, errors = [], []
            for tr in tool_results:
                r = tr["result"]
                if is_success(r):
                    msg = get_message(r)
                    if msg:
                        outputs.append(msg)
                else:
                    errors.append(f"[{tr['tool']}] {get_message(r)}")
            if outputs:
                response = response.rstrip() + "\n\n" + "\n\n".join(outputs)
            if errors:
                response = response.rstrip() + "\n\n⚠ " + "\n".join(errors)
        return response.strip() or "Done."

    async def health_check(self) -> dict:
        llm_health = await self.llm.check_health()
        mem_stats = self.memory.get_stats()
        tool_list = self.tools.list_tools()
        return {
            "ready": self._ready,
            "llm": llm_health,
            "memory": mem_stats,
            "tools_registered": len(tool_list),
            "tools": tool_list,
            "state": {
                "last_tool": self.state.get_field("last_tool"),
                "interaction_count": self.state.get_field("interaction_count"),
            },
        }
