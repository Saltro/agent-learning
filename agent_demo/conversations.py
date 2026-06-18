"""Conversation persistence helpers.

这个 demo 用 JSON 文件保存 LangChain message，而不是自己拼接文本历史。
这样可以保留 tool call、tool result 等结构化信息，`/resume` 恢复后模型仍能
理解之前调用过哪些工具。
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

from .config import CONVERSATION_DIR


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def conversation_path(conversation_id: str):
    return CONVERSATION_DIR / f"{conversation_id}.json"


def safe_title(text: str) -> str:
    title = " ".join(text.strip().split())
    return title[:60] if title else "Untitled conversation"


def new_conversation(first_user_message: str = "") -> dict[str, Any]:
    now = now_iso()
    return {
        "id": uuid.uuid4().hex[:12],
        "title": safe_title(first_user_message),
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def load_conversation(conversation_id: str) -> dict[str, Any]:
    path = conversation_path(conversation_id)
    if not path.exists():
        raise FileNotFoundError(f"会话不存在: {conversation_id}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_conversation(conversation: dict[str, Any], messages: list[BaseMessage]) -> None:
    CONVERSATION_DIR.mkdir(parents=True, exist_ok=True)
    conversation["updated_at"] = now_iso()
    conversation["messages"] = messages_to_dict(messages)
    path = conversation_path(conversation["id"])
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(conversation, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def conversation_messages(conversation: dict[str, Any]) -> list[BaseMessage]:
    return messages_from_dict(conversation.get("messages", []))


def list_conversations(limit: int = 20) -> list[dict[str, Any]]:
    if not CONVERSATION_DIR.exists():
        return []

    conversations = []
    for path in CONVERSATION_DIR.glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            turns = sum(
                1 for msg in data.get("messages", []) if msg.get("type") == "human"
            )
            if turns == 0:
                continue
            conversations.append(
                {
                    "id": data["id"],
                    "title": data.get("title", "Untitled conversation"),
                    "created_at": data.get("created_at", ""),
                    "updated_at": data.get("updated_at", ""),
                    "turns": turns,
                }
            )
        except Exception:
            continue

    conversations.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return conversations[:limit]
