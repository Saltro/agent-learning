"""Lightweight JSONL trace capture for local evals.

The trace format is intentionally small and stable. It records what the user
asked, which tools were called, summarized tool outcomes, and the final answer.
That is enough for deterministic smoke evals without committing to a hosted
observability platform.
"""

import json
from pathlib import Path
from typing import Any


class TraceRecorder:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event_type: str, **payload: Any) -> None:
        event = {"type": event_type, **payload}
        self.events.append(event)
        if not self.path:
            return
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def tool_calls(self) -> list[dict[str, Any]]:
        return [event for event in self.events if event.get("type") == "tool_call"]

    def tool_results(self) -> list[dict[str, Any]]:
        return [event for event in self.events if event.get("type") == "tool_result"]

    def final_answer(self) -> str:
        for event in reversed(self.events):
            if event.get("type") == "assistant_final":
                content = event.get("content")
                return content if isinstance(content, str) else ""
        return ""


def parse_tool_payload(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if not isinstance(content, str):
        return {"raw": content}
    try:
        payload = json.loads(content)
    except Exception:
        return {"raw": content}
    return payload if isinstance(payload, dict) else {"raw": payload}
