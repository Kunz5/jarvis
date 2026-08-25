"""
JARVIS Context Builder — v2
Builds enriched system prompt with:
  - User profile
  - Relevant memory chunks
  - Current state snapshot (last IDs, last actions)
  - Current datetime
  - Available tools summary
"""

from datetime import datetime
from typing import Optional
import pytz

from config.settings import USER_PROFILE, SYSTEM_PROMPT_TEMPLATE
from core.state_manager import StateManager
from core.logger import get_logger

log = get_logger("context")


class ContextBuilder:
    def __init__(self, memory_system):
        self.memory = memory_system
        self.profile = USER_PROFILE
        self.state = StateManager.get()

    async def build_system_prompt(self, query: str) -> str:
        memory_context = await self.memory.build_context_string(query)
        state_context = self.state.context_snapshot()

        try:
            tz = pytz.timezone(self.profile["timezone"])
            now = datetime.now(tz)
            dt_str = now.strftime("%A, %d %B %Y %H:%M %Z")
        except Exception:
            dt_str = datetime.now().strftime("%A, %d %B %Y %H:%M")

        subjects = ", ".join(self.profile.get("subjects", [])) or "Not specified"
        goals = ", ".join(self.profile.get("study_goals", [])) or "Not specified"
        projects = ", ".join(self.profile.get("current_projects", [])) or "None active"

        return SYSTEM_PROMPT_TEMPLATE.format(
            name=self.profile["name"],
            location=self.profile["location"],
            timezone=self.profile["timezone"],
            role=self.profile["role"],
            subjects=subjects,
            current_projects=projects,
            goals=goals,
            response_style=self.profile["response_style"],
            memory_context=memory_context,
            state_context=state_context,
            datetime=dt_str,
        )

    def build_messages(self, system_prompt: str, history: list[dict], query: str) -> list[dict]:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": query})
        return messages

    def estimate_complexity(self, query: str) -> str:
        t = query.lower()
        simple_kw = ["remind", "what time", "open", "close", "play", "pause", "quick", "hey", "hi"]
        complex_kw = ["research", "analyze", "explain", "why", "how does", "compare", "write", "plan",
                      "study plan", "summarize", "strategy", "comprehensive"]
        if len(query.split()) <= 8 and any(k in t for k in simple_kw):
            return "simple"
        if any(k in t for k in complex_kw) or len(query.split()) > 30:
            return "complex"
        return "complex"
