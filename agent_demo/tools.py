"""Tool definitions exposed to the LangGraph agent."""

import asyncio
import os
import shlex
from datetime import timedelta
from typing import Literal

from langchain_core.tools import tool
from langgraph.types import interrupt
from opensandbox.models import WriteEntry
from opensandbox.models.execd import RunCommandOpts
from tavily import TavilyClient

from .approval import yolo_mode_var
from .config import (
    MAX_FILE_CHARS,
    MAX_SHELL_OUTPUT_CHARS,
    MAX_WEB_CONTENT_CHARS,
    MAX_WEB_SNIPPET_CHARS,
    SHELL_TIMEOUT_SEC,
    WEB_SEARCH_RESULTS,
    WORKSPACE_ROOT,
)
from .json_utils import err, ok, result, truncate_text
from .sandbox import get_sandbox

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
_read_paths: set[str] = set()
_known_missing_paths: set[str] = set()


def reset_read_paths() -> None:
    _read_paths.clear()
    _known_missing_paths.clear()


def resolve_workspace_path(path: str) -> str:
    if path.startswith("/"):
        abs_path = path
    else:
        abs_path = f"{WORKSPACE_ROOT}/{path}"
    abs_path = os.path.normpath(abs_path)

    allowed_roots = (WORKSPACE_ROOT, "/tmp")
    if not any(os.path.commonpath([root, abs_path]) == root for root in allowed_roots):
        raise ValueError(f"路径越界: {path}（仅允许 {WORKSPACE_ROOT} 和 /tmp 下）")
    return abs_path


def should_write_without_read(
    abs_path: str,
    read_paths: set[str],
    known_missing_paths: set[str],
) -> tuple[bool, bool]:
    """Return whether the file can be written, and the effective overwrite flag."""
    if abs_path in read_paths:
        return True, False
    if abs_path in known_missing_paths:
        return True, True
    return False, False


def _trim_result(result: dict, max_chars: int) -> dict:
    content = result.get("content") or ""
    snippet, truncated = truncate_text(content, max_chars)
    return {
        "title": result.get("title", ""),
        "url": result.get("url", ""),
        "content": snippet,
        "score": result.get("score"),
        "truncated": truncated,
    }


@tool
async def search_web(
    query: str,
    max_results: int = WEB_SEARCH_RESULTS,
    max_snippet_chars: int = MAX_WEB_SNIPPET_CHARS,
) -> str:
    """搜索网络，返回较多候选结果和每条结果的短摘要。

    搜索工具只负责发现 URL 和摘要，默认不会拉取完整网页正文。
    需要精读某个结果时，下一步调用 fetch_web(url)。
    """
    max_results = max(1, min(max_results, 10))
    max_snippet_chars = max(200, min(max_snippet_chars, 2_000))
    loop = asyncio.get_running_loop()
    try:
        response = await loop.run_in_executor(
            None,
            lambda: tavily.search(
                query=query,
                max_results=max_results,
                include_raw_content=False,
                timeout=30,
            ),
        )
        results = [
            _trim_result(item, max_snippet_chars)
            for item in response.get("results", [])
        ]
        return ok({"query": query, "result_count": len(results), "results": results})
    except Exception as exc:
        return err(str(exc), "请确认 TAVILY_API_KEY 可用，或稍后重试。")


@tool
async def fetch_web(
    url: str,
    max_chars: int = MAX_WEB_CONTENT_CHARS,
    extract_depth: Literal["basic", "advanced"] = "basic",
) -> str:
    """读取指定 URL 的完整正文，适合在 search_web 之后精读页面。"""
    max_chars = max(1_000, min(max_chars, 40_000))
    loop = asyncio.get_running_loop()
    try:
        response = await loop.run_in_executor(
            None,
            lambda: tavily.extract(
                url,
                extract_depth=extract_depth,
                format="markdown",
                timeout=30,
            ),
        )
        results = response.get("results", [])
        if not results:
            return err(
                "未抽取到页面正文",
                "可以换用 search_web 的其他结果 URL，或把 extract_depth 设为 advanced。",
                {"url": url, "failed_results": response.get("failed_results", [])},
            )

        page = results[0]
        raw_content = page.get("raw_content") or page.get("content") or ""
        content, truncated = truncate_text(raw_content, max_chars)
        return ok(
            {
                "url": page.get("url", url),
                "content": content,
                "truncated": truncated,
                "content_chars": len(raw_content),
                "failed_results": response.get("failed_results", []),
            }
        )
    except Exception as exc:
        return err(str(exc), "请确认 URL 可访问，或尝试 extract_depth='advanced'。", {"url": url})


@tool
async def read_file(path: str, max_chars: int = MAX_FILE_CHARS) -> str:
    """读取沙箱工作目录内的文本文件。"""
    try:
        abs_path = resolve_workspace_path(path)
        sandbox = await get_sandbox()

        # 先用 shell 做轻量存在性检查，避免 OpenSandbox files API 在 404 时
        # 直接向终端打印底层 traceback，影响 demo 的交互体验。
        check = await sandbox.commands.run(f"test -f {shlex.quote(abs_path)}")
        if getattr(check, "exit_code", 1) != 0:
            _known_missing_paths.add(abs_path)
            return err(
                f"文件不存在: {path}",
                "如果你要创建新文件，可以直接调用 write_file；已有文件覆盖前仍需要先 read_file。",
                {"path": abs_path, "not_found": True},
            )

        content = await sandbox.files.read_file(abs_path)

        _read_paths.add(abs_path)
        _known_missing_paths.discard(abs_path)
        content, truncated = truncate_text(content, max_chars)

        return ok({"path": abs_path, "content": content, "truncated": truncated})
    except Exception as exc:
        msg = str(exc)
        if "SANDBOX_NOT_FOUND" in msg or "404" in msg:
            return err("沙箱已过期或不存在，请重新尝试。", "沙箱超时回收后需要重建，直接重试即可。")
        return err(msg[:200], "请确认路径在沙箱工作目录内，且为可读取的文本文件。")


@tool
async def write_file(path: str, content: str, overwrite: bool = False) -> str:
    """写入沙箱工作目录内的文本文件。

    已存在文件必须先 read_file 再覆盖；不存在的新文件允许直接创建。
    这保留了“覆盖前先看一眼”的安全边界，也不会卡住新建文件的常见任务。
    """
    try:
        abs_path = resolve_workspace_path(path)
        sandbox = await get_sandbox()

        if abs_path not in _read_paths and abs_path not in _known_missing_paths:
            check = await sandbox.commands.run(f"test -e {shlex.quote(abs_path)}")
            if getattr(check, "exit_code", 1) == 0:
                return err(
                    f"覆盖已有文件前必须先读取同一路径: {path}",
                    "请先调用 read_file(path) 查看现有内容，再调用 write_file(path, ...)。",
                    {"path": abs_path, "exists": True},
                )
            _known_missing_paths.add(abs_path)

        if abs_path in _known_missing_paths and not overwrite:
            overwrite = True

        can_write, implied_overwrite = should_write_without_read(
            abs_path,
            _read_paths,
            _known_missing_paths,
        )
        if implied_overwrite and not overwrite:
            overwrite = True

        if not can_write:
            return err(
                f"写入前无法确认文件状态: {path}",
                "请先调用 read_file(path)，或确认目标路径是新文件。",
            )

        await sandbox.files.write_files(
            [WriteEntry(path=abs_path, data=content, mode=644)]
        )
        _read_paths.add(abs_path)
        _known_missing_paths.discard(abs_path)

        return ok({"path": abs_path, "bytes": len(content), "overwrite": overwrite})
    except Exception as exc:
        msg = str(exc)
        if "SANDBOX_NOT_FOUND" in msg or "404" in msg:
            return err("沙箱已过期或不存在，请重新尝试。", "沙箱超时回收后需要重建，直接重试即可。")
        return err(msg[:200], "请确认路径在沙箱工作目录内，且目标文件可写。")


@tool
async def run_shell(
    command: str,
    timeout_sec: int = SHELL_TIMEOUT_SEC,
    max_output_chars: int = MAX_SHELL_OUTPUT_CHARS,
) -> str:
    """在沙箱工作目录中执行 shell 命令。非 yolo 模式下需要用户审批。"""
    try:
        # 非 yolo 模式下，shell 命令需要用户审批
        if not yolo_mode_var.get():
            approval = interrupt({
                "type": "shell_approval",
                "command": command,
                "timeout_sec": timeout_sec,
            })
            if approval == "reject":
                return err("用户拒绝执行该命令", "命令已被用户拒绝。")
            if isinstance(approval, str) and approval not in ("approve", "yes"):
                command = approval  # 用户编辑后的命令

        sandbox = await get_sandbox()
        workspace_command = f"cd {shlex.quote(WORKSPACE_ROOT)} && {command}"
        execution = await sandbox.commands.run(
            workspace_command,
            opts=RunCommandOpts(timeout=timedelta(seconds=timeout_sec)),
        )

        stdout = execution.logs.stdout[0].text if execution.logs.stdout else ""
        stderr = execution.logs.stderr[0].text if execution.logs.stderr else ""
        full_output = stdout + ("\n" + stderr if stderr else "")
        exit_code = execution.exit_code if hasattr(execution, "exit_code") else 0

        output, truncated = truncate_text(full_output, max_output_chars)

        return result(
            exit_code == 0,
            {
                "command": command,
                "workdir": WORKSPACE_ROOT,
                "exit_code": exit_code,
                "output": output,
                "truncated": truncated,
            }
        )
    except Exception as exc:
        # interrupt() 抛出的 GraphInterrupt 必须向上传播，否则审批机制失效
        from langgraph.errors import GraphInterrupt
        if isinstance(exc, GraphInterrupt):
            raise
        msg = str(exc)
        # 沙箱 404 说明沙箱已过期，提示重建
        if "SANDBOX_NOT_FOUND" in msg or "404" in msg:
            return err(
                "沙箱已过期或不存在，请重新尝试，系统会自动创建新沙箱。",
                "沙箱超时回收后需要重建，直接重试即可。",
            )
        return err(msg[:200], "请检查命令参数是否正确。")


@tool
async def ask_question(
    question: str,
    options: list[str] | None = None,
) -> str:
    """向用户提问并等待回答。支持提供选项让用户选择，用户也可以自由输入。

    当你需要用户的偏好、决策或额外信息时使用此工具。
    如果提供了 options，用户可以从中选择，也可以自由输入其他内容。

    Args:
        question: 要问用户的问题
        options: 可选的选项列表，用户可以从中选择
    """
    answer = interrupt({
        "type": "ask_question",
        "question": question,
        "options": options or [],
    })
    return str(answer)


@tool
async def delegate_to_subagent(
    task: str,
    context: str = "",
) -> str:
    """将子任务委派给子代理执行。子代理拥有独立的上下文，不会占用主代理的上下文窗口。

    适用于以下场景：
    - 需要搜索和阅读多个网页的调研任务
    - 需要多步工具调用的复杂操作
    - 主代理希望保持上下文精简时

    子代理完成后会返回简洁的总结，主代理只看到总结结果。

    Args:
        task: 要委派给子代理的任务描述
        context: 可选的背景信息，帮助子代理理解任务上下文
    """
    from .subagent import run_subagent

    try:
        summary = await run_subagent(task, context)
        return ok({"task": task, "summary": summary})
    except Exception as exc:
        return err(str(exc), "子代理执行失败，可以尝试直接在主代理中完成。")


TOOLS = [search_web, fetch_web, read_file, write_file, run_shell, ask_question, delegate_to_subagent]
