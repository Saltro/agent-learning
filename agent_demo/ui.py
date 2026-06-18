"""Terminal UI helpers.

`prompt-toolkit` is optional at import time so the demo still runs after a plain
`uv sync` from older lockfiles. When installed, it gives much better CJK input,
arrow-key editing, history, and slash-command completion than Python `input()`.
"""

import json
import sys
from typing import Any

from langchain_core.messages import BaseMessage

from .config import INPUT_HISTORY_PATH
from .conversations import conversation_messages, list_conversations

SLASH_COMMANDS = ["/help", "/history", "/sessions", "/resume", "/new", "/exit", "/quit"]


class ChatInput:
    def __init__(self) -> None:
        self._session = None
        if not sys.stdin.isatty():
            return
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.completion import WordCompleter
            from prompt_toolkit.history import FileHistory

            self._session = PromptSession(
                history=FileHistory(str(INPUT_HISTORY_PATH)),
                completer=WordCompleter(SLASH_COMMANDS, ignore_case=True),
                complete_while_typing=False,
            )
        except Exception:
            self._session = None

    async def prompt(self) -> str:
        if self._session is None:
            return input("\n你: ").strip()
        value = await self._session.prompt_async("\n你: ")
        return value.strip()


def print_help() -> None:
    print("可用命令：")
    print("- /exit 或 /quit：保存并退出")
    print("- /history：显示当前会话最近消息")
    print("- /sessions：列出历史会话")
    print("- /resume <conversation_id>：切换到指定历史会话")
    print("- /new：开始一个新会话")
    print("- /help：显示帮助")


def print_conversations(limit: int = 20) -> None:
    conversations = list_conversations(limit)
    if not conversations:
        print("暂无历史会话。")
        return

    print("历史会话：")
    for item in conversations:
        print(
            f"- {item['id']} | {item['turns']} turns | "
            f"{item['updated_at']} | {item['title']}"
        )


def message_role(message: BaseMessage) -> str:
    if message.type == "human":
        return "你"
    if message.type == "ai":
        return "助手"
    if message.type == "tool":
        return "工具"
    return message.type


def print_conversation_history(conversation: dict[str, Any], limit: int = 12) -> None:
    messages = conversation_messages(conversation)
    if not messages:
        print("当前会话还没有历史消息。")
        return

    print(f"最近 {min(limit, len(messages))} 条消息：")
    for msg in messages[-limit:]:
        content = msg.content
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        content = " ".join(content.split())
        if len(content) > 180:
            content = content[:180] + "..."
        print(f"{message_role(msg)}: {content}")


def print_full_conversation(conversation: dict[str, Any]) -> None:
    print(f"会话: {conversation['id']} | {conversation.get('title', '')}")
    print_conversation_history(conversation, limit=10_000)


def print_tool_call(name: str, args: dict[str, Any]) -> None:
    args_text = json.dumps(args, ensure_ascii=False)
    if len(args_text) > 500:
        args_text = args_text[:500] + "..."
    print(f"\nTool - {name} - {args_text}")


def summarize_tool_result(content: Any) -> str:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    try:
        payload = json.loads(text)
    except Exception:
        compact = " ".join(text.split())
        return compact[:300] + ("..." if len(compact) > 300 else "")

    parts = [f"ok={payload.get('ok')}"]
    for key in ("result_count", "url", "path", "command", "exit_code", "truncated"):
        if key in payload:
            parts.append(f"{key}={payload[key]}")
    if "content_chars" in payload:
        parts.append(f"content_chars={payload['content_chars']}")
    if "output" in payload:
        parts.append(f"output_chars={len(payload.get('output') or '')}")
    if "error" in payload:
        parts.append(f"error={payload['error']}")
    return ", ".join(parts)


def print_tool_result(name: str, content: Any) -> None:
    print(f"Tool - {name} - result: {summarize_tool_result(content)}")
