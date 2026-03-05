from typing import Annotated, Literal, TypedDict, Any, List
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import json
import shlex
import subprocess

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from tavily import TavilyClient
import os
from dotenv import load_dotenv
from langfuse.langchain import CallbackHandler

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
WORKSPACE_ROOT = Path.cwd().resolve()
MAX_FILE_CHARS = 10000
MAX_SHELL_OUTPUT_CHARS = 8000
SHELL_TIMEOUT_SEC = 10
ALLOWED_SHELL_COMMANDS = {
    "ls",
    "pwd",
    "cat",
    "head",
    "tail",
    "wc",
    "echo",
    "rg",
    "find",
    "git",
}
SESSION_READ_PATHS: set[str] = set()


class ReActPhase(Enum):
    THOUGHT = "Thought"
    ACTION = "Action"
    OBSERVATION = "Observation"


@dataclass
class ReActStep:
    phase: ReActPhase
    content: str
    tool_name: str | None = None
    tool_args: dict | None = None


def _ok(data: dict) -> str:
    return json.dumps({"ok": True, **data}, ensure_ascii=False)


def _err(error: str, hint: str = "", extra: dict | None = None) -> str:
    payload = {"ok": False, "error": error}
    if hint:
        payload["hint"] = hint
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _resolve_workspace_path(path: str) -> Path:
    target = (WORKSPACE_ROOT / path).resolve()
    if not str(target).startswith(str(WORKSPACE_ROOT)):
        raise ValueError(f"路径越界: {path}")
    return target


@tool
def search_web(query: str):
    """搜索网络获取最新信息"""
    print(f"  🔍 [搜索工具] 正在搜索: {query}")
    response = tavily.search(query=query, max_results=3)
    result = "\n\n".join(
        [
            f"[{i + 1}] {r['title']}\n{r['content']}"
            for i, r in enumerate(response["results"])
        ]
    )
    print(f"  ✅ [搜索工具] 找到 {len(response['results'])} 条结果")
    return result


@tool
def calculate(expression: str):
    """执行数学计算"""
    print(f"  🧮 [计算工具] 计算: {expression}")
    try:
        result = eval(expression)
        print(f"  ✅ [计算工具] 结果: {result}")
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


@tool
def read_file(path: str, max_chars: int = MAX_FILE_CHARS, encoding: str = "utf-8"):
    """读取工作目录内的文本文件"""
    print(f"  📖 [文件读取] path={path}")
    try:
        target = _resolve_workspace_path(path)
        if not target.exists():
            return _err(f"文件不存在: {path}")
        if not target.is_file():
            return _err(f"不是文件: {path}")

        content = target.read_text(encoding=encoding)
        SESSION_READ_PATHS.add(str(target))
        truncated = len(content) > max_chars
        if truncated:
            content = content[:max_chars]

        return _ok(
            {
                "path": str(target.relative_to(WORKSPACE_ROOT)),
                "content": content,
                "truncated": truncated,
            }
        )
    except Exception as e:
        return _err(str(e), "请确认路径在工作目录内，且为可读取的文本文件。")


@tool
def write_file(
    path: str,
    content: str,
    overwrite: bool = False,
    encoding: str = "utf-8",
):
    """写入工作目录内的文本文件，默认不覆盖已有文件；要求同路径先读后写"""
    print(f"  ✍️ [文件写入] path={path}, overwrite={overwrite}")
    try:
        target = _resolve_workspace_path(path)
        if str(target) not in SESSION_READ_PATHS:
            return _err(
                f"写入前必须先读取同一路径: {path}",
                "请先调用 read_file(path) 再调用 write_file(path, ...)。",
            )

        if target.exists() and not overwrite:
            return _err(
                f"目标文件已存在: {path}",
                "如需覆盖，请显式传入 overwrite=true。",
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding=encoding)
        return _ok(
            {"path": str(target.relative_to(WORKSPACE_ROOT)), "bytes": len(content)}
        )
    except Exception as e:
        return _err(str(e), "请确认路径在工作目录内，且目标文件可写。")


@tool
def list_dir(path: str = ".", recursive: bool = False, max_entries: int = 200):
    """列出工作目录内文件或目录"""
    print(f"  📂 [目录浏览] path={path}, recursive={recursive}")
    try:
        target = _resolve_workspace_path(path)
        if not target.exists():
            return _err(f"路径不存在: {path}")
        if not target.is_dir():
            return _err(f"不是目录: {path}")

        iterator = target.rglob("*") if recursive else target.iterdir()
        entries = []
        for idx, p in enumerate(iterator):
            if idx >= max_entries:
                break
            rel = p.relative_to(WORKSPACE_ROOT)
            entries.append({"path": str(rel), "type": "dir" if p.is_dir() else "file"})

        return _ok(
            {"path": str(target.relative_to(WORKSPACE_ROOT)), "entries": entries}
        )
    except Exception as e:
        return _err(str(e), "请确认路径在工作目录内，且为目录。")


def _check_shell_command(command: str) -> tuple[bool, str, bool]:
    """检查 shell 命令

    Returns:
        (是否安全, 提示信息, 是否在白名单)
    """
    blocked_tokens = ["|", "&&", "||", ";", ">", "<", "$(", "`"]
    if any(token in command for token in blocked_tokens):
        return False, "命令包含被禁止的 shell 语法（管道、重定向、命令拼接等）。", False

    try:
        parts = shlex.split(command)
    except ValueError as e:
        return False, f"命令解析失败: {e}", False

    if not parts:
        return False, "命令为空。", False

    head = parts[0]
    in_whitelist = head in ALLOWED_SHELL_COMMANDS

    if head == "git" and (len(parts) < 2 or parts[1] != "status"):
        return False, "当前仅允许 `git status`。", False

    if not in_whitelist:
        return True, f"命令不在白名单中: {head}", False

    return True, "", True


@tool
def run_shell(
    command: str,
    timeout_sec: int = SHELL_TIMEOUT_SEC,
    max_output_chars: int = MAX_SHELL_OUTPUT_CHARS,
    auto_approve: bool = False,
):
    """执行白名单 shell 命令（工作目录内）

    Args:
        command: 要执行的 shell 命令
        timeout_sec: 超时时间（秒）
        max_output_chars: 最大输出字符数
        auto_approve: 是否自动批准执行（默认需要用户确认）
    """
    print(f"  🖥️ [Shell] command={command}")
    safe, reason, in_whitelist = _check_shell_command(command)

    if not safe:
        return _err(reason, "命令包含不安全的语法，无法执行。")

    try:
        approved = auto_approve

        if not approved:
            import sys

            if in_whitelist:
                print(f"\n⚠️  确认执行白名单命令: `{command}`")
            else:
                print(f"\n⚠️  ⚠️  命令不在白名单中: `{command}`")
                print(f"⚠️  提示: {reason}")

            print("请在下方输入 yes 来批准执行，或输入其他内容拒绝:")

            try:
                if sys.stdin.isatty():
                    approval = input("> ").strip().lower()
                    approved = approval == "yes"
                else:
                    print("⚠️  非交互式终端，无法获取用户输入，自动拒绝执行")
                    approved = False
            except EOFError:
                print("⚠️  检测到 EOF，自动拒绝执行")
                approved = False

        if not approved:
            return _err(
                "用户拒绝执行 shell 命令",
                "用户输入 yes 后才会执行。你可以调整命令并再次请求确认。",
                extra={
                    "requires_approval": True,
                    "command": command,
                    "in_whitelist": in_whitelist,
                },
            )

        print(f"  ✅ 批准执行: {command}")

        proc = subprocess.run(
            shlex.split(command),
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        full_output = stdout + ("\n" + stderr if stderr else "")
        truncated = len(full_output) > max_output_chars
        if truncated:
            full_output = full_output[:max_output_chars]

        return _ok(
            {
                "command": command,
                "exit_code": proc.returncode,
                "output": full_output,
                "truncated": truncated,
            }
        )
    except subprocess.TimeoutExpired:
        return _err(f"命令超时（>{timeout_sec}s）", "请简化命令或提高 timeout_sec。")
    except Exception as e:
        return _err(str(e), "请检查命令参数是否正确。")


tools = [search_web, calculate, read_file, write_file, list_dir, run_shell]

REACT_SYSTEM_PROMPT = """你是一个使用 ReAct (Reasoning + Acting) 架构的 AI 助手。

请按照以下格式进行思考和行动：

1. Thought: 首先思考问题，分析需要做什么
2. Action: 决定使用什么工具
3. Observation: 观察工具返回的结果
4. 重复上述步骤直到你能给出最终答案

可用工具：
- Search: 搜索网络获取最新信息
- Calculate: 执行数学计算
- ReadFile: 读取工作目录内文本文件
- WriteFile: 写入工作目录内文本文件（默认不覆盖）
- ListDir: 列出工作目录内文件和目录
- RunShell: 执行白名单 shell 命令（如 ls、cat、rg、git status）

关键约束：
- 写文件前必须先读取同一路径文件（ReadFile -> WriteFile 同路径）
- 执行 RunShell 前必须先获得用户 yes/no 确认；用户拒绝时不要强行执行

请始终先思考，再行动！"""


class ReActAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    react_steps: List[ReActStep]


llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

llm_with_tools = llm.bind_tools(tools)


def thought_node(state: ReActAgentState):
    """推理节点 - Thought 阶段"""
    print("\n" + "=" * 60)
    print("💭 [ReAct: Thought] 正在思考...")
    print("=" * 60)

    messages = [{"role": "system", "content": REACT_SYSTEM_PROMPT}] + state["messages"]

    response = llm_with_tools.invoke(messages)

    step = ReActStep(
        phase=ReActPhase.THOUGHT,
        content=response.content if response.content else "思考中...",
    )

    if response.content:
        print(f"  🤔 {response.content}")

    return {
        "messages": [response],
        "react_steps": state.get("react_steps", []) + [step],
    }


def should_act(state: ReActAgentState) -> Literal["action", "final_answer"]:
    """决定是继续行动还是给出最终答案"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "action"
    return "final_answer"


def action_node(state: ReActAgentState):
    """行动节点 - Action 阶段"""
    print("\n" + "=" * 60)
    print("⚡ [ReAct: Action] 准备执行行动...")
    print("=" * 60)

    last_message = state["messages"][-1]
    steps = state.get("react_steps", [])

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tc in last_message.tool_calls:
            step = ReActStep(
                phase=ReActPhase.ACTION,
                content=f"执行工具: {tc['name']}",
                tool_name=tc["name"],
                tool_args=tc["args"],
            )
            steps.append(step)
            print(f"  🔧 调用工具: {tc['name']}")
            print(f"  📋 参数: {tc['args']}")

    return {"messages": state["messages"], "react_steps": steps}


def observation_node(state: ReActAgentState):
    """观察节点 - Observation 阶段"""
    print("\n" + "=" * 60)
    print("👁️ [ReAct: Observation] 观察结果...")
    print("=" * 60)

    last_message = state["messages"][-1]
    content = last_message.content if last_message.content else "无观察结果"

    step = ReActStep(
        phase=ReActPhase.OBSERVATION,
        content=content[:300] if len(content) > 300 else content,
    )

    display_content = content[:400] + "..." if len(content) > 400 else content
    print(f"  📄 {display_content}")

    return {
        "messages": state["messages"],
        "react_steps": state.get("react_steps", []) + [step],
    }


def final_answer_node(state: ReActAgentState):
    """最终答案节点"""
    print("\n" + "=" * 60)
    print("✅ [ReAct: Final Answer]")
    print("=" * 60)

    last_message = state["messages"][-1]

    return {"messages": [last_message], "react_steps": state.get("react_steps", [])}


tool_node = ToolNode(tools)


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


if __name__ == "__main__":
    query = input("请输入问题: ")
    print("\n🚀 开始执行...\n")

    # Initialize Langfuse handler
    langfuse_handler = (
        CallbackHandler()
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
        else None
    )
    if langfuse_handler:
        print("✅ Langfuse 监控已启用")
    else:
        print("⚠️ 未检测到 Langfuse 配置，监控已禁用")

    config = {"callbacks": [langfuse_handler]} if langfuse_handler else {}

    initial_state = {"messages": [("user", query)], "react_steps": []}

    iteration = 1
    for event in app.stream(initial_state, config=config):
        print(f"\n--- 迭代 {iteration} ---")
        iteration += 1

        for node_name, value in event.items():
            if node_name == "final_answer" and "messages" in value:
                msg = value["messages"][-1]
                if hasattr(msg, "content") and msg.content:
                    print("\n" + "=" * 60)
                    print("🎯 最终答案:")
                    print("=" * 60)
                    print(msg.content)
