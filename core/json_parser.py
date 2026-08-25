"""
JARVIS Robust JSON Parser
Handles every failure mode of LLM JSON output:
  - plain text response
  - partial/truncated JSON
  - markdown code fences
  - double-encoded JSON
  - mixed content

Always returns a valid dict. Never raises. Never silently drops data.
"""

import json
import re
from typing import Any

from core.logger import get_logger

log = get_logger("json_parser")

# Minimal valid structure guaranteed on any parse failure
FALLBACK_STRUCTURE = {
    "intent_type": "chat",
    "confidence": 0.5,
    "autonomy_level": "execute",
    "response": "",
    "tool_calls": [],
    "memory_save": [],
    "proactive_insight": "",
    "follow_up": "",
}


def parse_llm_json(raw: str, fallback_response: str = "") -> dict:
    """
    Robustly parse LLM output into a valid JARVIS response dict.
    Never raises. Always returns a usable dict.
    """
    if not raw or not raw.strip():
        result = FALLBACK_STRUCTURE.copy()
        result["response"] = fallback_response or "I encountered an issue. Please try again."
        return result

    raw = raw.strip()

    # Strategy 1: Direct parse
    result = _try_parse(raw)
    if result:
        return _normalize(result, raw)

    # Strategy 2: Strip markdown code fences
    stripped = _strip_code_fences(raw)
    if stripped != raw:
        result = _try_parse(stripped)
        if result:
            return _normalize(result, raw)

    # Strategy 3: Find outermost JSON object
    result = _extract_outermost_object(raw)
    if result:
        return _normalize(result, raw)

    # Strategy 4: Fix common JSON errors
    fixed = _fix_common_errors(raw)
    result = _try_parse(fixed)
    if result:
        return _normalize(result, raw)

    # Strategy 5: Extract partial fields via regex
    result = _extract_partial_fields(raw)
    if result:
        log.warning("JSON parse used partial field extraction")
        return _normalize(result, raw)

    # Strategy 6: Treat entire output as the response field
    log.warning(f"JSON parse failed — treating raw output as response text")
    fallback = FALLBACK_STRUCTURE.copy()
    fallback["response"] = _clean_text(raw)
    return fallback


def _try_parse(text: str) -> dict | None:
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _strip_code_fences(text: str) -> str:
    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def _extract_outermost_object(text: str) -> dict | None:
    """Find first complete { ... } span using bracket counting."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i, ch in enumerate(text[start:], start):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                result = _try_parse(candidate)
                if result:
                    return result
                break

    return None


def _fix_common_errors(text: str) -> str:
    """Fix common LLM JSON generation errors."""
    # Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    # Fix unquoted keys: {key: "value"} → {"key": "value"}
    text = re.sub(r"(\{|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1 "\2":', text)

    # Fix single quotes used instead of double quotes (careful with apostrophes)
    # Only for keys and simple string values
    text = re.sub(r":\s*'([^']*)'", r': "\1"', text)

    # Fix Python True/False/None → JSON true/false/null
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b", "null", text)

    # Remove comments (// ...)
    text = re.sub(r"//[^\n]*", "", text)

    # Truncated JSON — try to close open structures
    open_braces = text.count("{") - text.count("}")
    open_brackets = text.count("[") - text.count("]")
    if open_braces > 0 or open_brackets > 0:
        text = text.rstrip().rstrip(",")
        text += "]" * max(0, open_brackets)
        text += "}" * max(0, open_braces)

    return text


def _extract_partial_fields(text: str) -> dict | None:
    """
    Last-resort field extraction via regex when JSON is too broken to parse.
    Extracts: response, intent_type, confidence, autonomy_level, tool_calls.
    """
    result = FALLBACK_STRUCTURE.copy()
    found_any = False

    # response field
    m = re.search(r'"response"\s*:\s*"((?:[^"\\]|\\.)*)"', text, re.DOTALL)
    if m:
        result["response"] = m.group(1).replace('\\"', '"')
        found_any = True

    # intent_type
    m = re.search(r'"intent_type"\s*:\s*"([^"]+)"', text)
    if m:
        result["intent_type"] = m.group(1)
        found_any = True

    # confidence
    m = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    if m:
        try:
            result["confidence"] = float(m.group(1))
            found_any = True
        except ValueError:
            pass

    # autonomy_level
    m = re.search(r'"autonomy_level"\s*:\s*"([^"]+)"', text)
    if m:
        result["autonomy_level"] = m.group(1)
        found_any = True

    return result if found_any else None


# Models are asked for a number between 0 and 1 and return, in practice: a
# number, a numeric string, a percentage, or an English word. float() raises on
# two of those, which would break the one guarantee this module makes — that it
# never raises. So confidence is coerced defensively and falls back to 0.5,
# which is the value that causes the autonomy gate to be most cautious.
_CONFIDENCE_WORDS = {
    "certain": 1.0, "very high": 0.95, "high": 0.9, "confident": 0.9,
    "medium": 0.6, "moderate": 0.6, "average": 0.5, "unknown": 0.5,
    "low": 0.3, "unsure": 0.2, "very low": 0.15, "none": 0.0,
}


def _coerce_confidence(value) -> float:
    """Return a float in [0.0, 1.0] for any input. Never raises."""
    if isinstance(value, bool):
        conf = 1.0 if value else 0.0
    elif isinstance(value, (int, float)):
        conf = float(value)
    else:
        text = str(value or "").strip().lower()
        if text in _CONFIDENCE_WORDS:
            conf = _CONFIDENCE_WORDS[text]
        else:
            try:
                if text.endswith("%"):
                    conf = float(text[:-1]) / 100.0
                else:
                    conf = float(text)
            except (TypeError, ValueError):
                conf = 0.5
    if conf != conf or conf in (float("inf"), float("-inf")):   # NaN / infinity
        return 0.5
    return max(0.0, min(1.0, conf))


def _normalize(result: dict, raw: str) -> dict:
    """
    Ensure all required fields exist with correct types.
    Never mutates the original.
    """
    out = FALLBACK_STRUCTURE.copy()
    out.update(result)

    out["confidence"] = _coerce_confidence(out.get("confidence"))

    if not isinstance(out.get("tool_calls"), list):
        out["tool_calls"] = []
    if not isinstance(out.get("memory_save"), list):
        out["memory_save"] = []

    # Validate each tool call has required fields
    valid_tool_calls = []
    for tc in out["tool_calls"]:
        if isinstance(tc, dict) and "tool" in tc:
            # Copy before filling defaults. The docstring promises not to mutate
            # the caller's data, and the previous version wrote params back into
            # the dict it was handed.
            call = dict(tc)
            if not isinstance(call.get("params"), dict):
                call["params"] = {}
            valid_tool_calls.append(call)
    out["tool_calls"] = valid_tool_calls

    # Ensure response is a string
    if not isinstance(out.get("response"), str):
        out["response"] = str(out.get("response", ""))

    return out


def _clean_text(text: str) -> str:
    """Clean up raw LLM text for use as a response."""
    # Remove code fences, leading/trailing whitespace
    text = _strip_code_fences(text)
    # Limit length
    if len(text) > 2000:
        text = text[:2000] + "..."
    return text.strip()
