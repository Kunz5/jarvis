"""
Core package.

Exports are resolved lazily (PEP 562). Importing a leaf module such as
`core.json_parser` or `core.time_parser` — both of which depend on nothing
outside the standard library — used to pull in `core.llm`, and therefore
`httpx`, because this file imported every submodule eagerly at package import
time.

That had two consequences worth avoiding: the pure, deterministic parts of the
system could not be imported or tested without the full optional dependency set
installed, and CLI start-up paid for modules a given session might never touch.

The public API is unchanged: `from core import Brain` still works, and the
submodule is imported on first attribute access rather than on package import.
"""

from importlib import import_module
from typing import TYPE_CHECKING

_EXPORTS = {
    "Brain": ".brain",
    "BrainResponse": ".brain",
    "AutonomyGate": ".autonomy",
    "AutonomyLevel": ".autonomy",
    "GateDecision": ".autonomy",
    "LLMProvider": ".llm",
    "LLMResult": ".llm",
    "ContextBuilder": ".context",
    "IntentRouter": ".intent_router",
    "RouteResult": ".intent_router",
    "StateManager": ".state_manager",
    "TimeParser": ".time_parser",
    "parse_llm_json": ".json_parser",
    "standardize": ".tool_output",
    "ok": ".tool_output",
    "err": ".tool_output",
    "is_success": ".tool_output",
    "get_message": ".tool_output",
    "get_logger": ".logger",
    "EventLogger": ".logger",
    "polish_punctuation": ".input_polisher",
    "EmailParser": ".input_polisher",
    "LLMStructuringLayer": ".llm_structuring",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    try:
        module_path = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_path, __name__), name)
    globals()[name] = value          # cache, so this runs once per name
    return value


def __dir__():
    return __all__


if TYPE_CHECKING:  # keeps IDEs and static analysers fully aware of the API
    from .autonomy import AutonomyGate, AutonomyLevel, GateDecision
    from .brain import Brain, BrainResponse
    from .context import ContextBuilder
    from .input_polisher import EmailParser, polish_punctuation
    from .intent_router import IntentRouter, RouteResult
    from .json_parser import parse_llm_json
    from .llm import LLMProvider, LLMResult
    from .llm_structuring import LLMStructuringLayer
    from .logger import EventLogger, get_logger
    from .state_manager import StateManager
    from .time_parser import TimeParser
    from .tool_output import err, get_message, is_success, ok, standardize
