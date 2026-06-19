"""Small JSON helpers shared by tools and UI code."""

import json
from typing import Any


def ok(data: dict[str, Any]) -> str:
    return json.dumps({"ok": True, **data}, ensure_ascii=False)


def result(success: bool, data: dict[str, Any]) -> str:
    return json.dumps({"ok": success, **data}, ensure_ascii=False)


def err(error: str, hint: str = "", extra: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {"ok": False, "error": error}
    if hint:
        payload["hint"] = hint
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True
