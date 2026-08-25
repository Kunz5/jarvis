"""
JARVIS Context Builder
Assembles the enriched system prompt with memory injection on every call.
This is what prevents you from repeating context.
"""

from datetime import datetime
from typing import Optional
import pytz

from config.settings import USER_PROFILE, SYSTEM_PROMPT_TEMPLATE


class ContextBuilder:
    def __init__(self, memory_system):
        self.memory = memory_system
        self.profile = USER_PROFILE

    async def build_system_prompt(self, query: str) -> str:
        """
        Build the full system prompt for a request.
        Retrieves relevant memories and injects them.
        """
        # Get memory context relevant to this query
        memory_context = await self.memory.build_context_string(query)

        # Get current datetime in user's timezone
        try:
            tz = pytz.timezone(self.profile["timezone"])
            now = datetime.now(tz)
            dt_str = now.strftime("%A, %d %B %Y %H:%M %Z")
        except Exception:
            dt_str = datetime.now().strftime("%A, %d %B %Y %H:%M")

        # Format subjects and goals
        subjects = ", ".join(self.profile.get("subjects", [])) or "Not specified"
        goals = ", ".join(self.profile.get("study_goals", [])) or "Not specified"
        projects = ", ".join(self.profile.get("current_projects", [])) or "None active"

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            name=self.profile["name"],
            location=self.profile["location"],
            timezone=self.profile["timezone"],
            role=self.profile["role"],
            subjects=subjects,
            current_projects=projects,
            goals=goals,
            response_style=self.profile["response_style"],
            memory_context=memory_context,
            datetime=dt_str,
        )

        return system_prompt

    def build_messages(
        self,
        system_prompt: str,
        conversation_history: list[dict],
        user_query: str,
    ) -> list[dict]:
        """
        Assemble the full messages array for the LLM call.
        System prompt + conversation history + current query.
        """
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_query})
        return messages

    def estimate_complexity(self, query: str) -> str:
        """
        Estimate task complexity for model routing.
        Simple heuristic — no LLM call needed.
        """
        query_lower = query.lower()

        simple_keywords = [
            "remind", "reminder", "what time", "what day", "what date",
            "open", "close", "volume", "play", "pause", "stop",
            "quick", "fast", "simple", "just", "hey", "hi",
            "calculate", "math", "convert",
        ]

        complex_keywords = [
            "research", "analyze", "analyse", "explain", "why", "how does",
            "compare", "difference between", "write", "draft", "plan",
            "study plan", "summarize", "review", "strategy", "deep",
            "comprehensive", "detailed", "think about",
        ]

        query_word_count = len(query.split())

        if query_word_count <= 8 and any(k in query_lower for k in simple_keywords):
            return "simple"

        if any(k in query_lower for k in complex_keywords):
            return "complex"

        if query_word_count > 30:
            return "complex"

        return "complex"  # Default to complex for safety
