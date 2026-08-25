"""
JARVIS LLM Structuring Layer
The intelligence bridge between raw human language and structured tool params.

This is NOT a fallback. This is the primary intelligence layer for:
  - Email composition (understand intent, fix grammar, write professionally)
  - Calendar creation (infer title, time, duration from context)
  - Any task where raw input needs semantic understanding

The LLM is used DELIBERATELY here — not as a fallback, but as the
reasoning engine that transforms messy human language into perfect params.

Sign-off policy: Every email body ends with:
  Regards,
  Kunal

  (Sent by J.A.R.V.I.S)
"""

import json
from typing import Optional
from core.logger import get_logger, EventLogger
from core.json_parser import parse_llm_json

log = get_logger("llm_structuring")

# The sign-off appended to every outgoing email body
EMAIL_SIGNOFF = "\n\nRegards,\nKunal\n\n(Sent by J.A.R.V.I.S)"

# ─────────────────────────────────────────────────────────────────────────────
# SYSTEM PROMPTS — carefully engineered for reliable structured output
# ─────────────────────────────────────────────────────────────────────────────

EMAIL_STRUCTURING_PROMPT = """You are an email assistant for Kunal. Your job is to convert natural language instructions into a properly formatted email.

RULES:
1. Return ONLY valid JSON. No markdown, no explanation, no extra text.
2. Fix ALL typos and grammar errors in the body.
3. Make the body professional, clear, and human-quality.
4. If no subject is given, generate a suitable one from context.
5. If the tone is apologetic, make the body appropriately apologetic.
6. If the tone is formal, write formally. If casual, keep it natural.
7. NEVER add the sign-off — the system adds it automatically.
8. If "to" is not a valid email and looks like a name (e.g. "sir", "teacher", "mom"), leave it as-is and set "to_is_name": true.
9. Expand abbreviations naturally: "wont" → "won't", "cant" → "can't", "tmrw" → "tomorrow".

Return this exact JSON structure:
{
  "to": "email address or name",
  "to_is_name": false,
  "subject": "generated or extracted subject line",
  "body": "full email body, professionally written, NO sign-off",
  "tone": "formal/casual/apologetic/informational"
}"""

CALENDAR_STRUCTURING_PROMPT = """You are a calendar assistant. Convert natural language into a structured calendar event.

RULES:
1. Return ONLY valid JSON. No markdown, no explanation.
2. Extract or infer: title, start datetime, duration, description.
3. For start: use ISO 8601 format with timezone offset if possible, else "YYYY-MM-DDTHH:MM:SS".
4. If date is not specified, assume today.
5. If time is ambiguous (e.g. "4"), assume 4:00 PM if it's in the future, else 4:00 AM.
6. duration_minutes: integer. Default 60 if not specified.
7. title: short, clear, title-cased.

Return this exact JSON structure:
{
  "title": "Event Title",
  "start": "ISO datetime string",
  "duration_minutes": 60,
  "description": "optional notes",
  "location": ""
}"""

GENERAL_STRUCTURING_PROMPT = """You are JARVIS, an intelligent AI assistant. Convert the user's natural language request into a structured action.

RULES:
1. Return ONLY valid JSON. No markdown, no explanation.
2. Identify the tool to use and extract all parameters.
3. Fix typos and grammar in any text fields.
4. If intent is unclear, set tool to "chat" and provide a clarifying response.

Available tools: gmail_send, gmail_draft, gmail_reply, gmail_inbox, gmail_search,
calendar_create, calendar_list, calendar_update, calendar_delete, calendar_free_slots,
drive_list, drive_search, drive_read, drive_create_doc, web_search, create_note.

Return this exact JSON structure:
{
  "tool": "tool_name",
  "params": {},
  "response": "human-friendly confirmation of what you're doing",
  "confidence": 0.9
}"""


class LLMStructuringLayer:
    """
    Dedicated LLM intelligence layer.
    Called when deterministic routing isn't enough.
    """

    def __init__(self, llm_provider):
        self.llm = llm_provider

    async def structure_email(self, raw_input: str, partial_params: dict = None) -> dict:
        """
        Convert any natural language email instruction into complete, clean email params.
        Handles typos, implied recipients, missing subjects, tone adjustment.
        Always returns {to, subject, body} — never empty.
        """
        partial = partial_params or {}

        # Build context message with any already-extracted fields
        context_parts = [f"User instruction: {raw_input}"]
        if partial.get("to"):
            context_parts.append(f"Recipient already identified: {partial['to']}")
        if partial.get("subject"):
            context_parts.append(f"Subject already identified: {partial['subject']}")
        if partial.get("body"):
            context_parts.append(f"Body draft: {partial['body']}")

        messages = [
            {"role": "system", "content": EMAIL_STRUCTURING_PROMPT},
            {"role": "user", "content": "\n".join(context_parts)},
        ]

        llm_result = await self.llm.complete(messages, task_complexity="simple")

        if not llm_result.success:
            log.warning("LLM email structuring failed — using partial params")
            return self._fallback_email_params(raw_input, partial)

        extracted = parse_llm_json(llm_result.content)
        EventLogger.log("llm_structuring", {"type": "email", "to": extracted.get("to", ""), "success": True})

        # Merge: LLM fills what's missing, partial_params take priority for explicit fields
        result = {
            "to":      partial.get("to") or extracted.get("to", ""),
            "subject": partial.get("subject") or extracted.get("subject", ""),
            "body":    self._compose_body(
                           partial.get("body") or extracted.get("body", "")
                       ),
        }

        # Warn if recipient looks like a name, not email
        if extracted.get("to_is_name") and not partial.get("to"):
            result["_recipient_is_name"] = True

        return result

    async def structure_calendar(self, raw_input: str, partial_params: dict = None) -> dict:
        """
        Convert natural language into complete calendar event params.
        """
        partial = partial_params or {}

        messages = [
            {"role": "system", "content": CALENDAR_STRUCTURING_PROMPT},
            {"role": "user", "content": raw_input},
        ]

        llm_result = await self.llm.complete(messages, task_complexity="simple")

        if not llm_result.success:
            return partial

        extracted = parse_llm_json(llm_result.content)

        # Merge: partial params take priority (they came from deterministic router)
        result = {
            "title":            partial.get("title") or extracted.get("title", ""),
            "start":            partial.get("start") or extracted.get("start", ""),
            "duration_minutes": partial.get("duration_minutes") or extracted.get("duration_minutes", 60),
            "description":      extracted.get("description", ""),
            "location":         extracted.get("location", ""),
        }

        EventLogger.log("llm_structuring", {"type": "calendar", "title": result["title"], "success": True})
        return result

    async def structure_general(self, raw_input: str, conversation_history: list = None) -> dict:
        """
        General-purpose structuring for any intent not handled by the router.
        Returns tool + params + response.
        """
        history = conversation_history or []

        messages = [
            {"role": "system", "content": GENERAL_STRUCTURING_PROMPT},
        ]
        # Include last 4 conversation turns for context
        messages.extend(history[-4:])
        messages.append({"role": "user", "content": raw_input})

        llm_result = await self.llm.complete(messages, task_complexity="complex")

        if not llm_result.success:
            return {
                "tool": "chat",
                "params": {},
                "response": "I'm having trouble understanding that. Could you rephrase?",
                "confidence": 0.0,
            }

        return parse_llm_json(llm_result.content)

    # ─── Helpers ────────────────────────────────────────────────────────────

    def _compose_body(self, body: str) -> str:
        """Append the standard sign-off to an email body."""
        if not body:
            return body
        # Don't double-add the sign-off
        if "Sent by J.A.R.V.I.S" in body:
            return body
        # Don't double-add if sign-off already present in some form
        if body.rstrip().endswith("Kunal"):
            return body + "\n\n(Sent by J.A.R.V.I.S)"
        return body.rstrip() + EMAIL_SIGNOFF

    def _fallback_email_params(self, raw_input: str, partial: dict) -> dict:
        """Deterministic fallback when LLM is unavailable."""
        # At minimum, preserve what we have and construct a minimal body
        body = partial.get("body") or raw_input
        return {
            "to":      partial.get("to", ""),
            "subject": partial.get("subject", "Message from JARVIS"),
            "body":    self._compose_body(body),
        }

    def needs_structuring(self, tool: str, params: dict) -> bool:
        """
        Decide if this tool call needs LLM structuring.
        Email tools always benefit. Calendar creation with missing fields too.
        """
        email_tools = {"gmail_send", "gmail_draft", "gmail_reply"}
        if tool in email_tools:
            # Always run through LLM structuring for email — it improves quality
            return True
        if tool == "calendar_create":
            return not params.get("title") or not params.get("start")
        return False
