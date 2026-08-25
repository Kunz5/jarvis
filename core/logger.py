"""
JARVIS Structured Logger
Every system event logged: intent, tool selection, params, result, errors.
Log to file + console (debug mode). Zero dependencies beyond stdlib.
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

_fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")

_file_handler = logging.FileHandler(LOG_DIR / "jarvis.log", encoding="utf-8")
_file_handler.setFormatter(_fmt)
_file_handler.setLevel(logging.DEBUG)

# Console output — only show CRITICAL errors to user (everything else in logs/jarvis.log)
# Set JARVIS_DEBUG=1 to see debug output on console
DEBUG_MODE = os.getenv("JARVIS_DEBUG", "").lower() in ("1", "true", "yes")

_console_handler = logging.StreamHandler(sys.stderr)
_console_handler.setFormatter(_fmt)
_console_handler.setLevel(logging.DEBUG if DEBUG_MODE else logging.CRITICAL)


def get_logger(name: str) -> logging.Logger:
    log = logging.getLogger(f"jarvis.{name}")
    log.setLevel(logging.DEBUG)
    if not log.handlers:
        log.addHandler(_file_handler)
        log.addHandler(_console_handler)
    log.propagate = False
    return log


class EventLogger:
    """Structured event logger — writes JSON lines to events.jsonl for audit trail."""

    _path = LOG_DIR / "events.jsonl"

    @classmethod
    def log(cls, event_type: str, data: dict):
        entry = {
            "ts": datetime.now().isoformat(),
            "event": event_type,
            **data,
        }
        with open(cls._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    @classmethod
    def intent(cls, raw: str, domain: str, confidence: float, method: str):
        cls.log("intent", {"input": raw[:120], "domain": domain, "confidence": round(confidence, 3), "method": method})

    @classmethod
    def tool_call(cls, tool: str, params: dict, result_status: str):
        cls.log("tool_call", {"tool": tool, "params": str(params)[:200], "result": result_status})

    @classmethod
    def llm_call(cls, model: str, attempt: int, success: bool, error: str = ""):
        cls.log("llm_call", {"model": model, "attempt": attempt, "success": success, "error": error})

    @classmethod
    def state_update(cls, key: str, value: Any):
        cls.log("state_update", {"key": key, "value": str(value)[:100]})

    @classmethod
    def error(cls, component: str, message: str, exc: str = ""):
        cls.log("error", {"component": component, "message": message, "exc": exc[:300]})
