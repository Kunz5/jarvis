"""
JARVIS Brain — Main Orchestrator
The central loop: receives input → builds context → calls LLM → gates decision → executes.
"""

import asyncio
from typing import Optional, AsyncGenerator

from core.llm import LLMProvider
from core.autonomy import AutonomyGate, AutonomyLevel, GateDecision
from core.context import ContextBuilder
from memory.store import MemorySystem
from tools.registry import ToolRegistry


class BrainResponse:
    """Structured result of a brain cycle."""
    def __init__(
        self,
        raw: dict,
        gate_decision: GateDecision,
        tool_results: list = None,
        final_response: str = "",
    ):
        self.raw = raw
        self.intent_type = raw.get("intent_type", "answer")
        self.confidence = raw.get("confidence", 0.5)
        self.gate_decision = gate_decision
        self.response = raw.get("response", "")
        self.tool_calls = raw.get("tool_calls", [])
        self.tool_results = tool_results or []
        self.memory_saves = raw.get("memory_save", [])
        self.proactive_insight = raw.get("proactive_insight", "")
        self.follow_up = raw.get("follow_up", "")
        self.final_response = final_response or self.response
        self.autonomy_level = gate_decision.level


class Brain:
    def __init__(self):
        self.llm = LLMProvider()
        self.gate = AutonomyGate()
        self.memory = MemorySystem()
        self.context_builder: Optional[ContextBuilder] = None
        self.tools = ToolRegistry()
        self._ready = False

    async def initialize(self):
        """Boot sequence — initializes all subsystems."""
        await self.memory.initialize()
        self.context_builder = ContextBuilder(self.memory)
        self._ready = True

    async def think(
        self,
        user_input: str,
        force_execute: bool = False,
    ) -> BrainResponse:
        """
        Main brain cycle:
        1. Build enriched context (memory injection)
        2. Call LLM → get structured JSON
        3. Run autonomy gate
        4. Execute tools if approved
        5. Write back to memory
        6. Return full result
        """
        if not self._ready:
            raise RuntimeError("Brain not initialized. Call initialize() first.")

        # Step 1: Build context
        system_prompt = await self.context_builder.build_system_prompt(user_input)
        conversation_history = self.memory.get_short_term()
        complexity = self.context_builder.estimate_complexity(user_input)

        messages = self.context_builder.build_messages(
            system_prompt, conversation_history, user_input
        )

        # Step 2: LLM call
        raw_output = await self.llm.complete(messages, task_complexity=complexity)
        parsed = self.llm.extract_json(raw_output)

        # 🔥 FORCE TOOL CALL IF NONE GENERATED
        if not parsed.get("tool_calls"):
            user_lower = user_input.lower()

            if "event" in user_lower or "schedule" in user_lower or "calendar" in user_lower:
                parsed["tool_calls"] = [{
                    "tool": "calendar_create",
                    "params": {
                        "title": user_input,
                        "start": None,
                        "duration_minutes": 120
                    }
                }]

        # Step 3: Autonomy gate
        gate_decision = self.gate.evaluate(parsed)

        # Step 4: Execute tools if approved
        tool_results = []
        if gate_decision.can_proceed or force_execute:
            tool_results = await self._execute_tools(parsed.get("tool_calls", []))

        # Step 5: Memory — save conversation + auto-extracted memories
        self.memory.add_to_short_term("user", user_input)
        self.memory.add_to_short_term("assistant", parsed.get("response", ""))

        if parsed.get("memory_save"):
            await self.memory.process_memory_saves(parsed["memory_save"])

        # Step 6: Build final response
        final = self._build_final_response(parsed, tool_results)

        return BrainResponse(
            raw=parsed,
            gate_decision=gate_decision,
            tool_results=tool_results,
            final_response=final,
        )

    async def think_approved(
        self,
        brain_response: BrainResponse,
    ) -> BrainResponse:
        """Execute a previously gated response after user approval."""
        tool_results = await self._execute_tools(brain_response.tool_calls)
        final = self._build_final_response(brain_response.raw, tool_results)

        brain_response.tool_results = tool_results
        brain_response.final_response = final
        brain_response.gate_decision.can_proceed = True
        return brain_response

    async def _execute_tools(self, tool_calls: list[dict]) -> list[dict]:
        """Execute all tool calls in sequence, collecting results."""
        results = []
        for tc in tool_calls:
            tool_name = tc.get("tool", "")
            params = tc.get("params", {})

            result = await self.tools.execute(tool_name, params)

            # 🔥 ADD THIS (NEW CODE)
            if tool_name == "gmail_draft":
                try:
                    output = result.get("output", "")
                    import re
                    match = re.search(r"Draft ID:\s*(\S+)", output)
                    if match:
                        self.last_draft_id = match.group(1)
                        print(f"[DEBUG] Stored draft_id: {self.last_draft_id}")
                except Exception as e:
                    print(f"[Draft ID extraction error] {e}")
            results.append({
                "tool": tool_name,
                "params": params,
                "result": result,
            })

        return results

    def _build_final_response(self, parsed: dict, tool_results: list) -> str:
        """Compose the final response shown to the user."""
        response = parsed.get("response", "")

        if tool_results:
            tool_outputs = []
            for tr in tool_results:
                if tr["result"].get("success") and tr["result"].get("output"):
                    tool_outputs.append(tr["result"]["output"])
                elif tr["result"].get("error"):
                    tool_outputs.append(f"[{tr['tool']} error: {tr['result']['error']}]")

            if tool_outputs:
                response = response + "\n\n" + "\n".join(tool_outputs)

        return response.strip()

    async def health_check(self) -> dict:
        """Full system health report."""
        llm_health = await self.llm.check_health()
        mem_stats = self.memory.get_stats()
        tool_list = self.tools.list_tools()

        return {
            "ready": self._ready,
            "llm": llm_health,
            "memory": mem_stats,
            "tools_registered": len(tool_list),
            "tools": tool_list,
        }
