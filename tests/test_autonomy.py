"""
The autonomy gate is the only thing between the model and an irreversible
action. It classifies by tool name rather than by the model's own intent label,
precisely so that a confused or manipulated model cannot talk its way past it.
These tests assert that property directly.
"""
from core.autonomy import AutonomyGate, AutonomyLevel

gate = AutonomyGate()


def decide(tool, **extra):
    payload = {"tool_calls": [{"tool": tool}], "confidence": 0.9}
    payload.update(extra)
    return gate.evaluate(payload)


def test_destructive_tools_require_approval():
    for tool in ["gmail_send", "calendar_delete", "run_command", "delete_file"]:
        assert decide(tool).level == AutonomyLevel.APPROVE, tool


def test_creating_tools_advise_first():
    for tool in ["calendar_create", "calendar_update", "gmail_draft", "write_file"]:
        assert decide(tool).level == AutonomyLevel.ADVISE, tool


def test_read_only_tools_execute():
    for tool in ["calendar_list", "gmail_inbox", "drive_search", "read_file", "web_search"]:
        assert decide(tool).level == AutonomyLevel.EXECUTE, tool


def test_high_confidence_cannot_downgrade_approval():
    """A model claiming certainty must not be able to skip confirmation."""
    assert decide("gmail_send", confidence=1.0).level == AutonomyLevel.APPROVE


def test_model_supplied_autonomy_level_is_ignored():
    """The classification comes from the tool, never from the model's opinion."""
    d = gate.evaluate({
        "tool_calls": [{"tool": "gmail_send"}],
        "confidence": 0.99,
        "autonomy_level": "execute",      # the model asks to skip the gate
        "intent_type": "trusted",
    })
    assert d.level == AutonomyLevel.APPROVE
    assert not d.can_proceed


def test_approval_blocks_immediate_execution():
    assert decide("gmail_send").can_proceed is False
    assert decide("calendar_list").can_proceed is True


def test_unknown_tool_has_a_defined_outcome():
    d = decide("some_tool_that_does_not_exist")
    assert d.level in set(AutonomyLevel)
