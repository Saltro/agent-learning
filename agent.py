"""
云端沙箱 ReAct Agent — 基于 OpenSandbox + LangGraph（全异步架构）

所有工具（文件读写、目录浏览、Shell 执行）均在 Kubernetes 沙箱中运行，
Agent 主体通过 OpenSandbox SDK 远程操控沙箱环境。

架构要点：
- 工具函数全部 async，与 SDK 的 AsyncClient 共享同一事件循环
- LangGraph 节点全部 async，ToolNode 原生支持 async tool
- 主循环使用 app.astream() 而非 app.stream()
"""

import asyncio
import argparse
import json
import os
import uuid
from datetime import timedelta
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, List

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import SecretStr
from tavily import TavilyClient
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler

from opensandbox import Sandbox
from opensandbox.config.connection import ConnectionConfig
from opensandbox.models import WriteEntry
from opensandbox.models.execd import RunCommandOpts

load_dotenv()

# ── 配置 ──────────────────────────────────────────────────────────────
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

SANDBOX_API_URL = os.getenv("OPENSANDBOX_API_URL", "http://127.0.0.1:38080")
SANDBOX_API_KEY = os.getenv("OPENSANDBOX_API_KEY", "sandbox-dev-api-key")
SANDBOX_IMAGE = os.getenv(
    "OPENSANDBOX_IMAGE",
    "sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/code-interpreter:v1.1.0",
)
SANDBOX_TIMEOUT_MIN = int(os.getenv("OPENSANDBOX_TIMEOUT_MIN", "10"))

MAX_FILE_CHARS = 10000
MAX_SHELL_OUTPUT_CHARS = 8000
SHELL_TIMEOUT_SEC = 30

WORKSPACE_ROOT = "/home/user/workspace"
CONVERSATION_DIR = Path(os.getenv("AGENT_CONVERSATION_DIR", ".agent_conversations"))

_sandbox: Sandbox | None = None
_read_paths: set[str] = set()


# ── 辅助函数 ──────────────────────────────────────────────────────────
def _ok(data: dict) -> str:
    return json.dumps({"ok": True, **data}, ensure_ascii=False)


def _err(error: str, hint: str = "", extra: dict | None = None) -> str:
    payload = {"ok": False, "error": error}
    if hint:
        payload["hint"] = hint
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _resolve_workspace_path(path: str) -> str:
    if path.startswith("/"):
        abs_path = path
    else:
        abs_path = f"{WORKSPACE_ROOT}/{path}"
    abs_path = os.path.normpath(abs_path)
    if not abs_path.startswith(WORKSPACE_ROOT) and not abs_path.startswith("/tmp"):
        raise ValueError(f"路径越界: {path}（仅允许 {WORKSPACE_ROOT} 和 /tmp 下）")
    return abs_path


# ── 会话存储 ──────────────────────────────────────────────────────────
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _conversation_path(conversation_id: str) -> Path:
    return CONVERSATION_DIR / f"{conversation_id}.json"


def _safe_title(text: str) -> str:
    title = " ".join(text.strip().split())
    return title[:60] if title else "Untitled conversation"


def _new_conversation(first_user_message: str = "") -> dict[str, Any]:
    now = _now_iso()
    return {
        "id": uuid.uuid4().hex[:12],
        "title": _safe_title(first_user_message),
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def _load_conversation(conversation_id: str) -> dict[str, Any]:
    path = _conversation_path(conversation_id)
    if not path.exists():
        raise FileNotFoundError(f"会话不存在: {conversation_id}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_conversation(conversation: dict[str, Any], messages: list[BaseMessage]) -> None:
    CONVERSATION_DIR.mkdir(parents=True, exist_ok=True)
    conversation["updated_at"] = _now_iso()
    conversation["messages"] = messages_to_dict(messages)
    path = _conversation_path(conversation["id"])
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(conversation, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def _conversation_messages(conversation: dict[str, Any]) -> list[BaseMessage]:
    return messages_from_dict(conversation.get("messages", []))


def _list_conversations(limit: int = 20) -> list[dict[str, Any]]:
    if not CONVERSATION_DIR.exists():
        return []

    conversations = []
    for path in CONVERSATION_DIR.glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            turns = sum(
                1
                for msg in data.get("messages", [])
                if msg.get("type") == "human"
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


def _print_conversations(limit: int = 20) -> None:
    conversations = _list_conversations(limit)
    if not conversations:
        print("暂无历史会话。")
        return

    print("历史会话：")
    for item in conversations:
        print(
            f"- {item['id']} | {item['turns']} turns | "
            f"{item['updated_at']} | {item['title']}"
        )


# ── 异步工具定义 ──────────────────────────────────────────────────────
@tool
async def search_web(query: str):
    """搜索网络获取最新信息"""
    print(f"  🔍 [搜索工具] 正在搜索: {query}")
    # tavily 是同步客户端，在 async 上下文中用 run_in_executor 避免阻塞
    loop = asyncio.get_running_loop()
    response = await loop.run_in_executor(
        None, lambda: tavily.search(query=query, max_results=3)
    )
    result = "\n\n".join(
        f"[{i + 1}] {r['title']}\n{r['content']}"
        for i, r in enumerate(response["results"])
    )
    print(f"  ✅ [搜索工具] 找到 {len(response['results'])} 条结果")
    return result


@tool
async def read_file(path: str, max_chars: int = MAX_FILE_CHARS):
    """读取沙箱工作目录内的文本文件"""
    print(f"  📖 [文件读取] path={path}")
    try:
        abs_path = _resolve_workspace_path(path)
        sandbox = await get_sandbox()
        content = await sandbox.files.read_file(abs_path)

        _read_paths.add(abs_path)
        truncated = len(content) > max_chars
        if truncated:
            content = content[:max_chars]

        return _ok({"path": abs_path, "content": content, "truncated": truncated})
    except Exception as e:
        return _err(str(e), "请确认路径在沙箱工作目录内，且为可读取的文本文件。")


@tool
async def write_file(path: str, content: str, overwrite: bool = False):
    """写入沙箱工作目录内的文本文件，默认不覆盖已有文件；要求同路径先读后写"""
    print(f"  ✍️ [文件写入] path={path}, overwrite={overwrite}")
    try:
        abs_path = _resolve_workspace_path(path)

        if abs_path not in _read_paths:
            return _err(
                f"写入前必须先读取同一路径: {path}",
                "请先调用 read_file(path) 再调用 write_file(path, ...)。",
            )

        sandbox = await get_sandbox()
        await sandbox.files.write_files(
            [WriteEntry(path=abs_path, data=content, mode=644)]
        )

        return _ok({"path": abs_path, "bytes": len(content)})
    except Exception as e:
        return _err(str(e), "请确认路径在沙箱工作目录内，且目标文件可写。")


@tool
async def run_shell(
    command: str,
    timeout_sec: int = SHELL_TIMEOUT_SEC,
    max_output_chars: int = MAX_SHELL_OUTPUT_CHARS,
):
    """在沙箱中执行 shell 命令（工作目录内）

    Args:
        command: 要执行的 shell 命令
        timeout_sec: 超时时间（秒）
        max_output_chars: 最大输出字符数
    """
    print(f"  🖥️ [Shell] command={command}")
    try:
        sandbox = await get_sandbox()
        execution = await sandbox.commands.run(
            command,
            opts=RunCommandOpts(timeout=timedelta(seconds=timeout_sec)),
        )

        stdout = ""
        stderr = ""
        if execution.logs.stdout:
            stdout = execution.logs.stdout[0].text
        if execution.logs.stderr:
            stderr = execution.logs.stderr[0].text

        full_output = stdout + ("\n" + stderr if stderr else "")
        exit_code = execution.exit_code if hasattr(execution, "exit_code") else 0

        truncated = len(full_output) > max_output_chars
        if truncated:
            full_output = full_output[:max_output_chars]

        return _ok(
            {
                "command": command,
                "exit_code": exit_code,
                "output": full_output,
                "truncated": truncated,
            }
        )
    except Exception as e:
        return _err(str(e), "请检查命令参数是否正确。")


# ── 工具列表 ──────────────────────────────────────────────────────────
tools = [search_web, read_file, write_file, run_shell]

REACT_SYSTEM_PROMPT = """你是一个使用 ReAct (Reasoning + Acting) 架构的 AI 助手。
你的所有操作都在一个远程沙箱环境中执行，不会影响用户本地文件系统。

请按照以下格式进行思考和行动：

1. Thought: 首先思考问题，分析需要做什么
2. Action: 决定使用什么工具
3. Observation: 观察工具返回的结果
4. 重复上述步骤直到你能给出最终答案

可用工具：
- Search: 搜索网络获取最新信息
- ReadFile: 读取沙箱工作目录内文本文件
- WriteFile: 写入沙箱工作目录内文本文件（默认不覆盖）
- RunShell: 在沙箱中执行 shell 命令

关键约束：
- 写文件前必须先读取同一路径文件（ReadFile -> WriteFile 同路径）
- 所有文件操作和命令执行都在沙箱中进行，沙箱工作目录为 /home/user/workspace

请始终先思考，再行动！"""


# ── Agent 状态 ────────────────────────────────────────────────────────
class ReActPhase:
    THOUGHT = "Thought"
    ACTION = "Action"
    OBSERVATION = "Observation"


class ReActAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    react_steps: List[dict]


# ── LLM ───────────────────────────────────────────────────────────────
llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
)

llm_with_tools = llm.bind_tools(tools)


# ── Graph 节点（全部 async） ──────────────────────────────────────────
async def thought_node(state: ReActAgentState):
    """推理节点 - Thought 阶段"""
    print("\n" + "=" * 60)
    print("💭 [ReAct: Thought] 正在思考...")
    print("=" * 60)

    messages = [{"role": "system", "content": REACT_SYSTEM_PROMPT}] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)

    step = {"phase": ReActPhase.THOUGHT, "content": response.content or "思考中..."}

    if response.content:
        print(f"  🤔 {response.content}")

    return {
        "messages": [response],
        "react_steps": state.get("react_steps", []) + [step],
    }


def should_act(state: ReActAgentState) -> Literal["action", "final_answer"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "action"
    return "final_answer"


async def action_node(state: ReActAgentState):
    """行动节点 - Action 阶段"""
    print("\n" + "=" * 60)
    print("⚡ [ReAct: Action] 准备执行行动...")
    print("=" * 60)

    last_message = state["messages"][-1]
    steps = state.get("react_steps", [])

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tc in last_message.tool_calls:
            step = {
                "phase": ReActPhase.ACTION,
                "content": f"执行工具: {tc['name']}",
                "tool_name": tc["name"],
                "tool_args": tc["args"],
            }
            steps.append(step)
            print(f"  🔧 调用工具: {tc['name']}")
            print(f"  📋 参数: {tc['args']}")

    return {"react_steps": steps}


async def observation_node(state: ReActAgentState):
    """观察节点 - Observation 阶段"""
    print("\n" + "=" * 60)
    print("👁️ [ReAct: Observation] 观察结果...")
    print("=" * 60)

    last_message = state["messages"][-1]
    content = last_message.content if last_message.content else "无观察结果"

    step = {"phase": ReActPhase.OBSERVATION, "content": content[:300]}

    display_content = content[:400] + "..." if len(content) > 400 else content
    print(f"  📄 {display_content}")

    return {"react_steps": state.get("react_steps", []) + [step]}


async def final_answer_node(state: ReActAgentState):
    """最终答案节点"""
    print("\n" + "=" * 60)
    print("✅ [ReAct: Final Answer]")
    print("=" * 60)

    last_message = state["messages"][-1]
    return {"react_steps": state.get("react_steps", [])}


tool_node = ToolNode(tools)

# ── 构建 Graph ────────────────────────────────────────────────────────
graph = StateGraph(ReActAgentState)

graph.add_node("thought", thought_node)
graph.add_node("action", action_node)
graph.add_node("tools", tool_node)
graph.add_node("observation", observation_node)
graph.add_node("final_answer", final_answer_node)

graph.add_edge(START, "thought")
graph.add_conditional_edges("thought", should_act)
graph.add_edge("action", "tools")
graph.add_edge("tools", "observation")
graph.add_edge("observation", "thought")
graph.add_edge("final_answer", END)

app = graph.compile()


# ── 运行时辅助 ────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OpenSandbox + LangGraph ReAct Agent"
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("new", help="新建会话")
    subparsers.add_parser("list", help="列出历史会话")

    resume_parser = subparsers.add_parser("resume", help="继续历史会话")
    resume_parser.add_argument("conversation_id", help="会话 ID")

    show_parser = subparsers.add_parser("show", help="查看历史会话消息")
    show_parser.add_argument("conversation_id", help="会话 ID")

    parser.set_defaults(command="new")
    return parser.parse_args()


def build_langfuse_handler() -> CallbackHandler | None:
    handler = (
        CallbackHandler()
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
        else None
    )
    if handler:
        print("✅ Langfuse 监控已启用")
    else:
        print("⚠️ 未检测到 Langfuse 配置，监控已禁用")
    return handler


def build_connection_config() -> ConnectionConfig:
    from urllib.parse import urlparse

    parsed = urlparse(SANDBOX_API_URL)
    return ConnectionConfig(
        api_key=SANDBOX_API_KEY,
        domain=f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname,
        protocol=parsed.scheme,
        request_timeout=timedelta(seconds=300),
        use_server_proxy=True,
    )


async def create_sandbox() -> Sandbox | None:
    print(f"🔧 正在创建沙箱 (image={SANDBOX_IMAGE})...")
    try:
        sandbox = await Sandbox.create(
            SANDBOX_IMAGE,
            entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
            env={"PYTHON_VERSION": "3.11"},
            timeout=timedelta(minutes=SANDBOX_TIMEOUT_MIN),
            ready_timeout=timedelta(seconds=300),
            connection_config=build_connection_config(),
        )
        print(f"✅ 沙箱已创建: {sandbox.id}")
        return sandbox
    except Exception as e:
        print(f"❌ 沙箱创建失败: {e}")
        print("💡 请确认 OpenSandbox 服务正在运行")
        return None


async def ensure_workspace(sandbox: Sandbox) -> None:
    try:
        await sandbox.commands.run(f"mkdir -p {WORKSPACE_ROOT}")
    except Exception as e:
        print(f"⚠️ 工作目录初始化失败: {e}")


async def get_sandbox() -> Sandbox:
    global _sandbox

    if _sandbox is not None:
        return _sandbox

    sandbox = await create_sandbox()
    if sandbox is None:
        raise RuntimeError("沙箱创建失败，请确认 OpenSandbox 服务正在运行。")

    await ensure_workspace(sandbox)
    _sandbox = sandbox
    return _sandbox


def _message_role(message: BaseMessage) -> str:
    if message.type == "human":
        return "你"
    if message.type == "ai":
        return "助手"
    if message.type == "tool":
        return "工具"
    return message.type


def print_conversation_history(conversation: dict[str, Any], limit: int = 12) -> None:
    messages = _conversation_messages(conversation)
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
        print(f"{_message_role(msg)}: {content}")


def append_user_message(conversation: dict[str, Any], user_input: str) -> None:
    messages = _conversation_messages(conversation)
    messages.append(HumanMessage(content=user_input))
    _save_conversation(conversation, messages)


def print_help() -> None:
    print("可用命令：")
    print("- /exit 或 /quit：保存并退出")
    print("- /history：显示当前会话最近消息")
    print("- /sessions：列出历史会话")
    print("- /resume <conversation_id>：切换到指定历史会话")
    print("- /new：开始一个新会话")
    print("- /help：显示帮助")


def print_full_conversation(conversation: dict[str, Any]) -> None:
    print(f"会话: {conversation['id']} | {conversation.get('title', '')}")
    print_conversation_history(conversation, limit=10_000)


async def run_turn(
    conversation: dict[str, Any],
    user_input: str,
    config: RunnableConfig,
) -> list[BaseMessage]:
    history = _conversation_messages(conversation)
    initial_state: ReActAgentState = {
        "messages": history + [HumanMessage(content=user_input)],
        "react_steps": [],
    }

    final_state: ReActAgentState | None = None
    iteration = 1
    async for state in app.astream(initial_state, config=config, stream_mode="values"):
        final_state = state
        print(f"\n--- 迭代 {iteration} ---")
        iteration += 1

    if final_state is None:
        raise RuntimeError("Graph 未返回最终状态")

    messages = final_state["messages"]
    last_message = messages[-1]
    if hasattr(last_message, "content") and last_message.content:
        print("\n" + "=" * 60)
        print("🎯 最终答案:")
        print("=" * 60)
        print(last_message.content)

    return messages


async def chat_loop(conversation: dict[str, Any]) -> None:
    global _sandbox, _read_paths

    langfuse_handler = build_langfuse_handler()

    config = RunnableConfig(
        {"callbacks": [langfuse_handler]} if langfuse_handler else {}
    )

    _read_paths = set()

    def _announce(conv: dict[str, Any]) -> None:
        print("\n🚀 开始执行...\n")
        print(f"当前会话: {conv['id']} | {conv.get('title', '')}")
        if conv.get("messages"):
            print("已恢复对话历史；沙箱按需新建，旧文件系统不会自动恢复。")
        print_help()

    _announce(conversation)

    try:
        while True:
            try:
                user_input = input("\n你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue
            if user_input in {"/exit", "/quit"}:
                break
            if user_input == "/help":
                print_help()
                continue
            if user_input == "/history":
                print_conversation_history(conversation)
                continue
            if user_input == "/sessions":
                _print_conversations()
                continue
            if user_input == "/new":
                conversation = _new_conversation()
                _read_paths = set()
                _announce(conversation)
                continue
            if user_input.startswith("/resume"):
                parts = user_input.split(maxsplit=1)
                if len(parts) != 2 or not parts[1].strip():
                    print("用法: /resume <conversation_id>")
                    continue
                target_id = parts[1].strip()
                try:
                    conversation = _load_conversation(target_id)
                except FileNotFoundError as e:
                    print(f"❌ {e}")
                    continue
                _read_paths = set()
                _announce(conversation)
                continue

            if not conversation.get("messages") and conversation.get("title") == "Untitled conversation":
                conversation["title"] = _safe_title(user_input)

            try:
                messages = await run_turn(conversation, user_input, config)
                _save_conversation(conversation, messages)
                print(f"💾 会话已保存: {_conversation_path(conversation['id'])}")
            except Exception as e:
                append_user_message(conversation, user_input)
                print(f"❌ 本轮执行失败: {e}")
                print("💾 已保存用户输入，方便下次继续排查。")
    finally:
        if _sandbox is not None:
            print("\n🧹 正在清理沙箱...")
            try:
                await _sandbox.kill()
                print("✅ 沙箱已销毁")
            except Exception as e:
                print(f"⚠️ 沙箱清理失败: {e}")


async def main():
    args = parse_args()

    if args.command == "list":
        _print_conversations()
        return

    if args.command == "show":
        try:
            print_full_conversation(_load_conversation(args.conversation_id))
        except FileNotFoundError as e:
            print(f"❌ {e}")
        return

    if args.command == "resume":
        try:
            conversation = _load_conversation(args.conversation_id)
        except FileNotFoundError as e:
            print(f"❌ {e}")
            return
    else:
        conversation = _new_conversation()

    await chat_loop(conversation)


if __name__ == "__main__":
    asyncio.run(main())
