"""
JARVIS Brain — v3.1 Production Orchestrator

Execution pipeline:
  Step 0 — Input Polishing        (deterministic, always runs)
  Step 1 — Intent Router          (deterministic fast path)
  Step 2 — LLM Structuring Layer  (intelligence: params + tone + grammar)
  Step 3 — Param Completion       (state: fill missing IDs)
  Step 4 — Autonomy Gate          (tool-level safety)
  Step 5 — Execution              (retry + self-correction)
  Step 6 — Memory write-back
  Step 7 — Response generation

The LLM Structuring Layer (Step 2) is NOT a fallback.
It is the intelligence that transforms messy human language into perfect params.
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
from core.input_polisher import polish_punctuation, EmailParser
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

    async def think(self, user_input: str, force_execute: bool = False) -> BrainResponse:
        if not self._ready:
            raise RuntimeError("Brain not initialized.")

        # Step 0: Polish
        polished = polish_punctuation(user_input)
        self.state.update(last_input=polished)

        # Step 1: Deterministic router
        route = self.router.route(polished)
        parsed, used_llm, routed = await self._build_parsed(polished, route)

        # Step 2: LLM Structuring Layer (intelligence — always runs for email/calendar)
        parsed = await self._run_structuring_layer(parsed, polished, route)

        # Step 3: Tool guarantee
        if route and not parsed.get("tool_calls") and route.confidence >= ROUTER_CONFIDENCE_THRESHOLD:
            parsed = self._inject_tool_calls(parsed, route)

        # Step 4: Param completion from state
        parsed = self._complete_params_from_state(parsed)

        # Step 5: Autonomy gate
        gate_decision = self.gate.evaluate(parsed)

        # Step 6: Execute
        tool_results = []
        if gate_decision.can_proceed or force_execute:
            tool_results = await self._execute_with_retry(parsed.get("tool_calls", []), polished)
            self._update_state_from_results(parsed.get("tool_calls", []), tool_results)

        # Step 7: Memory
        self.memory.add_to_short_term("user", polished)
        self.memory.add_to_short_term("assistant", parsed.get("response", ""))
        if parsed.get("memory_save"):
            await self.memory.process_memory_saves(parsed["memory_save"])

        # Step 8: Build response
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

    # ── Step 1 helper ──────────────────────────────────────────────────────

    async def _build_parsed(self, user_input: str, route: Optional[RouteResult]) -> tuple[dict, bool, bool]:
        if route and route.confidence >= ROUTER_CONFIDENCE_THRESHOLD and not route.requires_llm_params:
            return self._route_to_parsed(route, user_input), False, True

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

        if route:
            log.warning("LLM failed — using router fallback")
            parsed = self._route_to_parsed(route, user_input)
            parsed["response"] = f"Running {route.action} (LLM unavailable)."
            return parsed, False, True

        log.error("LLM and router both failed")
        return {
            "intent_type": "chat", "confidence": 0.0, "autonomy_level": "execute",
            "response": "I'm having trouble reaching the AI model. Please check that Ollama is running (`ollama serve`).",
            "tool_calls": [], "memory_save": [],
        }, False, False

    # ── Step 2: LLM Structuring Layer ─────────────────────────────────────

    async def _run_structuring_layer(
        self, parsed: dict, user_input: str, route: Optional[RouteResult]
    ) -> dict:
        """
        Proactive intelligence step.
        Runs for email and calendar to ensure human-quality params.
        """
        tool_calls = parsed.get("tool_calls", [])

        # If no tool_calls yet but router detected email intent, create a shell
        if not tool_calls and route and route.domain == "gmail":
            tool_calls = [{"tool": route.tool, "params": route.params or {}}]
            parsed["tool_calls"] = tool_calls

        for tc in tool_calls:
            tool = tc.get("tool", "")
            params = tc.get("params", {})

            if tool in ("gmail_send", "gmail_draft", "gmail_reply"):
                structured = await self.structuring.structure_email(user_input, partial_params=params)

                if structured.pop("_recipient_is_name", False):
                    parsed["response"] = (
                        f"Drafted the email, but '{structured.get('to')}' "
                        f"doesn't look like an email address — please provide a valid one before sending."
                    )
                    parsed["autonomy_level"] = "advise"

                tc["params"] = {**params, **structured}
                if tool == "gmail_send":
                    parsed["autonomy_level"] = "approve"
                log.info(f"Email structured: to={tc['params'].get('to')}, subject={tc['params'].get('subject')}")

            elif tool == "calendar_create":
                if not params.get("title") or not params.get("start"):
                    structured = await self.structuring.structure_calendar(user_input, partial_params=params)
                    tc["params"] = {**params, **structured}
                    log.info(f"Calendar structured: title={tc['params'].get('title')}, start={tc['params'].get('start')}")

        return parsed

    # ── Helpers ────────────────────────────────────────────────────────────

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

    # ── Execution ──────────────────────────────────────────────────────────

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

    def _build_final_response(self, parsed: dict, tool_results: list) -> str:
        response = parsed.get("response", "")
        if tool_results:
            outputs = []
            errors = []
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
