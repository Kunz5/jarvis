"""
JARVIS Tool Output Standardizer
ALL tool outputs normalized to: {status, data, message}
No variation. No legacy formats. Handles old-format {success, output, error} too.
"""

from typing import Any


def standardize(raw: Any) -> dict:
    """
    Convert any tool output to standard format:
    {
        "status": "success" | "error",
        "data": {...} | None,
        "message": "human-readable string"
    }
    """
    if isinstance(raw, dict):
        # Already standard format
        if "status" in raw and "message" in raw:
            return _ensure_complete(raw)

        # Legacy Phase 1 format: {success, output, error}
        if "success" in raw:
            if raw["success"]:
                return {
                    "status": "success",
                    "data": {"output": raw.get("output", "")},
                    "message": str(raw.get("output", "") or "Done."),
                }
            else:
                return {
                    "status": "error",
                    "data": None,
                    "message": str(raw.get("error", "Unknown error")),
                }

        # Some other dict — wrap it
        return {
            "status": "success",
            "data": raw,
            "message": str(raw.get("message", str(raw)[:200])),
        }

    if isinstance(raw, str):
        return {
            "status": "success",
            "data": {"output": raw},
            "message": raw,
        }

    if raw is None:
        return {
            "status": "error",
            "data": None,
            "message": "Tool returned no output.",
        }

    # Anything else
    return {
        "status": "success",
        "data": {"output": str(raw)},
        "message": str(raw)[:500],
    }


def ok(message: str, data: dict = None) -> dict:
    return {
        "status": "success",
        "data": data or {},
        "message": message,
    }


def err(message: str, data: dict = None) -> dict:
    return {
        "status": "error",
        "data": data or {},
        "message": message,
    }


def _ensure_complete(raw: dict) -> dict:
    return {
        "status": raw.get("status", "success"),
        "data": raw.get("data", {}),
        "message": raw.get("message", ""),
    }


def is_success(result: dict) -> bool:
    return result.get("status") == "success"


def get_message(result: dict) -> str:
    return result.get("message", "")


def get_data(result: dict, key: str = None, default: Any = None) -> Any:
    data = result.get("data", {})
    if key is None:
        return data
    if isinstance(data, dict):
        return data.get(key, default)
    return default
