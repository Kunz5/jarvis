"""
The LLM is the least reliable component in the system, and its output is the
only thing standing between a user request and a tool call. These tests pin
down the contract that parse_llm_json() must hold no matter what comes back:
always a dict, always the required keys, never an exception.
"""
import pytest
from core.json_parser import parse_llm_json, FALLBACK_STRUCTURE

REQUIRED = set(FALLBACK_STRUCTURE)


def assert_shape(result):
    assert isinstance(result, dict)
    assert REQUIRED.issubset(result), f"missing keys: {REQUIRED - set(result)}"
    assert isinstance(result["tool_calls"], list)


def test_clean_json():
    r = parse_llm_json('{"intent_type":"tool","confidence":0.9,'
                       '"response":"ok","tool_calls":[{"tool":"calendar_today"}]}')
    assert_shape(r)
    assert r["tool_calls"][0]["tool"] == "calendar_today"


def test_markdown_fenced():
    r = parse_llm_json('```json\n{"intent_type":"chat","response":"hello"}\n```')
    assert_shape(r)
    assert r["response"] == "hello"


def test_bare_fence():
    r = parse_llm_json('```\n{"intent_type":"chat","response":"hi"}\n```')
    assert_shape(r)


def test_plain_prose_becomes_chat():
    r = parse_llm_json("Sure, I can help with that.")
    assert_shape(r)
    assert r["response"]


def test_json_embedded_in_prose():
    r = parse_llm_json('Here you go:\n{"intent_type":"chat","response":"embedded"}\nHope that helps!')
    assert_shape(r)


def test_double_encoded():
    r = parse_llm_json('"{\\"intent_type\\": \\"chat\\", \\"response\\": \\"nested\\"}"')
    assert_shape(r)


def test_truncated_json_does_not_raise():
    assert_shape(parse_llm_json('{"intent_type":"tool","tool_calls":[{"tool":"gmail_inbox"'))


def test_empty_and_whitespace():
    assert_shape(parse_llm_json(""))
    assert_shape(parse_llm_json("   \n  "))


def test_fallback_response_is_used():
    r = parse_llm_json("", fallback_response="the model timed out")
    assert r["response"] == "the model timed out"


@pytest.mark.parametrize("garbage", [
    "{{{{", "[]", "null", "true", "\x00\x01binary", "{'single':'quotes'}",
    "<html><body>502 Bad Gateway</body></html>", "}{", '{"a":', "NaN",
])
def test_never_raises_on_garbage(garbage):
    assert_shape(parse_llm_json(garbage))


def test_confidence_is_numeric():
    r = parse_llm_json('{"intent_type":"chat","confidence":"high","response":"x"}')
    assert isinstance(r["confidence"], (int, float))


# ── Regression tests for bugs this suite found ─────────────────────────────

@pytest.mark.parametrize("value,expected", [
    (0.8, 0.8), ("0.8", 0.8), ("80%", 0.8), ("high", 0.9), ("low", 0.3),
    ("banana", 0.5), (None, 0.5), (5.0, 1.0), (-3, 0.0), (True, 1.0),
    (float("nan"), 0.5), (float("inf"), 0.5), ([], 0.5), ({}, 0.5),
])
def test_confidence_coercion_never_raises(value, expected):
    """A model returning a WORD for confidence used to raise ValueError inside
    the one function documented as never raising."""
    import json as _json
    raw = _json.dumps({"intent_type": "chat", "response": "x", "confidence": None})
    r = parse_llm_json(raw)
    assert isinstance(r["confidence"], float)

    from core.json_parser import _coerce_confidence
    assert _coerce_confidence(value) == pytest.approx(expected)


def test_confidence_word_survives_full_parse():
    r = parse_llm_json('{"intent_type":"chat","confidence":"high","response":"x"}')
    assert_shape(r)
    assert r["confidence"] == pytest.approx(0.9)


def test_does_not_mutate_caller_tool_calls():
    """_normalize promised not to mutate its input and then wrote params back
    into the caller's dict."""
    payload = {"intent_type": "tool", "response": "",
               "tool_calls": [{"tool": "calendar_today"}]}
    import copy
    before = copy.deepcopy(payload)
    from core.json_parser import _normalize
    out = _normalize(payload, "")
    assert payload == before, "input was mutated"
    assert out["tool_calls"][0]["params"] == {}
