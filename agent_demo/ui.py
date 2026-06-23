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

SLASH_COMMANDS = ["/help", "/history", "/sessions", "/resume", "/new", "/stats", "/graph", "/exit", "/quit"]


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

    async def prompt_approval(self) -> str:
        """等待用户审批（y/n/e）。"""
        if self._session is None:
            return input("  执行该命令? [y/n/e(编辑)]: ").strip().lower()
        value = await self._session.prompt_async("  执行该命令? [y/n/e(编辑)]: ")
        return value.strip().lower()

    async def prompt_edit(self, default: str) -> str:
        """让用户编辑命令。返回编辑后的命令，空输入返回空字符串。"""
        if self._session is None:
            print(f"  原始命令: {default}")
            return input("  编辑后: ").strip()
        # prompt-toolkit 支持默认值编辑
        value = await self._session.prompt_async("  编辑命令: ", default=default)
        return value.strip()


def print_help() -> None:
    print("可用命令：")
    print("- /exit 或 /quit：保存并退出")
    print("- /history：显示当前会话最近消息")
    print("- /sessions：列出历史会话")
    print("- /resume <conversation_id>：切换到指定历史会话")
    print("- /new：开始一个新会话")
    print("- /stats：显示当前会话累计统计（token、耗时、成本）")
    print("- /graph：显示上一轮 LangGraph 执行路径")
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
    output_tokens = max(1, len(text) // 4) if text else 0
    try:
        payload = json.loads(text)
    except Exception:
        compact = " ".join(text.split())
        prefix = compact[:120] + ("..." if len(compact) > 120 else "")
        return f"Unknown - Output tokens {output_tokens} - Output Prefix {prefix}"

    success = bool(payload.get("ok"))
    if success and "exit_code" in payload:
        success = payload.get("exit_code") == 0
    status = "Success" if success else "Failed"
    prefix_source = ""

    results = payload.get("results")
    if isinstance(results, list) and results:
        first = results[0] if isinstance(results[0], dict) else {}
        title = first.get("title") or first.get("url") or "untitled"
        prefix_source = f"results={len(results)}; first={title}"

    if not prefix_source and payload.get("path"):
        prefix_source = f"path={payload['path']}; bytes={payload.get('bytes', 'n/a')}"

    if not prefix_source and payload.get("url"):
        prefix_source = (
            f"url={payload['url']}; content_chars={payload.get('content_chars', 'n/a')}"
        )

    if not prefix_source and payload.get("command"):
        prefix_source = (
            f"command={payload['command']}; exit_code={payload.get('exit_code', 'n/a')}"
        )

    for key in ("output", "content", "error", "hint"):
        if prefix_source:
            break
        value = payload.get(key)
        if isinstance(value, str) and value:
            prefix_source = " ".join(value.split())
    if not prefix_source:
        keys = ", ".join(sorted(str(key) for key in payload.keys()))
        prefix_source = f"keys={keys}"
    prefix = prefix_source[:120] + ("..." if len(prefix_source) > 120 else "")
    return f"{status} - Output tokens {output_tokens} - Output Prefix {prefix}"


def print_tool_result(name: str, content: Any) -> None:
    print(f"Tool result - {name} - {summarize_tool_result(content)}")


def print_ask_question(question: str, options: list[str] | None = None) -> None:
    """显示 agent 向用户提出的问题。"""
    print(f"\nAgent 提问: {question}")
    if options:
        for i, opt in enumerate(options, start=1):
            print(f"  {i}. {opt}")


def print_shell_approval(command: str) -> None:
    """显示待审批的 shell 命令。"""
    print(f"\n待审批命令: {command}")


# ---- 子代理显示 ----
# 使用 ANSI 颜色和缩进区分子代理输出与主代理输出

_SUBAGENT_DIM = "\033[2m"       # 暗淡
_SUBAGENT_CYAN = "\033[36m"     # 青色
_SUBAGENT_RESET = "\033[0m"     # 重置


def print_subagent_start(task: str) -> None:
    """子代理开始执行时显示。"""
    print(f"\n{_SUBAGENT_DIM}{_SUBAGENT_CYAN}  Subagent - Start - task={task[:80]}{_SUBAGENT_RESET}")


def print_subagent_tool_call(name: str, args: dict[str, Any]) -> None:
    """子代理的工具调用，缩进 + 暗淡青色。"""
    args_text = json.dumps(args, ensure_ascii=False)
    if len(args_text) > 300:
        args_text = args_text[:300] + "..."
    print(f"{_SUBAGENT_DIM}{_SUBAGENT_CYAN}    Tool - {name} - {args_text}{_SUBAGENT_RESET}")


def print_subagent_tool_result(name: str, content: Any) -> None:
    """子代理的工具结果，缩进 + 暗淡。"""
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    summary = _compact_summary(text, max_len=120)
    print(f"{_SUBAGENT_DIM}    Tool result - {name} - {summary}{_SUBAGENT_RESET}")


def print_subagent_text(text: str) -> None:
    """子代理的文本输出（流式 token 或最终回答片段）。"""
    print(f"{_SUBAGENT_DIM}{_SUBAGENT_CYAN}{text}{_SUBAGENT_RESET}", end="", flush=True)


def print_subagent_end(summary: str) -> None:
    """子代理执行结束时显示。"""
    compact = " ".join(summary.split())
    if len(compact) > 150:
        compact = compact[:150] + "..."
    print(f"{_SUBAGENT_DIM}{_SUBAGENT_CYAN}  Subagent - Done - {compact}{_SUBAGENT_RESET}")


def _compact_summary(text: str, max_len: int = 120) -> str:
    """将工具结果压缩为简短摘要。"""
    try:
        payload = json.loads(text)
        ok = payload.get("ok", True)
        status = "ok" if ok else "err"
        # 尝试提取关键信息
        for key in ("command", "path", "url", "query", "error"):
            val = payload.get(key)
            if val:
                return f"{status}; {key}={str(val)[:max_len]}"
        keys = ", ".join(sorted(payload.keys()))
        return f"{status}; keys=[{keys}]"
    except Exception:
        compact = " ".join(text.split())
        return compact[:max_len] + ("..." if len(compact) > max_len else "")


# ---- 统计信息输出 ----

def print_stats_summary(stats: dict[str, Any]) -> None:
    """输出会话累计统计摘要。

    Args:
        stats: SessionStats.session_summary() 返回的字典
    """
    print()
    print("=" * 50)
    print("会话统计汇总")
    print("=" * 50)
    print(f"轮次数:      {stats['turns']}")
    print(f"总耗时:      {stats['total_duration']:.2f}s")
    print(f"工具耗时:    {stats['tools_duration']:.2f}s")
    print(f"LLM 耗时:    {stats['total_duration'] - stats['tools_duration']:.2f}s")
    print("-" * 50)
    print(f"Input tokens:  {stats['input_tokens']:,}")
    print(f"Output tokens: {stats['output_tokens']:,}")
    print(f"Total tokens:  {stats['total_tokens']:,}")
    print("-" * 50)
    print(f"输入单价:    ${stats['input_cost_per_1k']:.5f} / 1k tokens")
    print(f"输出单价:    ${stats['output_cost_per_1k']:.5f} / 1k tokens")
    print(f"累计成本:    ${stats['total_cost']:.6f}")
    print("=" * 50)


def print_turn_stats(turn_stats: Any) -> None:
    """输出单轮统计摘要。

    Args:
        turn_stats: TurnStats 数据类实例
    """
    t = turn_stats
    ttft_str = f" | TTFT {t.ttft:.2f}s" if t.ttft is not None else ""
    print()
    print(
        f"Stats - Turn {t.turn_number} - "
        f"Time {t.turn_duration:.1f}s | "
        f"LLM {t.llm_duration:.1f}s | "
        f"Tools {t.tools_duration:.1f}s"
        f"{ttft_str}"
    )
    print(
        f"Tokens - Input {t.token_usage.input_tokens} | "
        f"Output {t.token_usage.output_tokens} | "
        f"Total {t.token_usage.total_tokens}"
    )
    print(
        f"Cost   - ${t.turn_cost:.5f} (total ${t.session_cost:.5f})"
    )
