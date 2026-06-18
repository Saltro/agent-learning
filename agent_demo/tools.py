"""Tool definitions exposed to the LangGraph agent."""

import asyncio
import os
from datetime import timedelta
from typing import Literal

from langchain_core.tools import tool
from opensandbox.models import WriteEntry
from opensandbox.models.execd import RunCommandOpts
from tavily import TavilyClient

from .config import (
    MAX_FILE_CHARS,
    MAX_SHELL_OUTPUT_CHARS,
    MAX_WEB_CONTENT_CHARS,
    MAX_WEB_SNIPPET_CHARS,
    SHELL_TIMEOUT_SEC,
    WEB_SEARCH_RESULTS,
    WORKSPACE_ROOT,
)
from .json_utils import err, ok, truncate_text
from .sandbox import get_sandbox

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
_read_paths: set[str] = set()


def reset_read_paths() -> None:
    _read_paths.clear()


def resolve_workspace_path(path: str) -> str:
    if path.startswith("/"):
        abs_path = path
    else:
        abs_path = f"{WORKSPACE_ROOT}/{path}"
    abs_path = os.path.normpath(abs_path)
    if not abs_path.startswith(WORKSPACE_ROOT) and not abs_path.startswith("/tmp"):
        raise ValueError(f"路径越界: {path}（仅允许 {WORKSPACE_ROOT} 和 /tmp 下）")
    return abs_path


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
        content = await sandbox.files.read_file(abs_path)

        _read_paths.add(abs_path)
        content, truncated = truncate_text(content, max_chars)

        return ok({"path": abs_path, "content": content, "truncated": truncated})
    except Exception as exc:
        return err(str(exc), "请确认路径在沙箱工作目录内，且为可读取的文本文件。")


@tool
async def write_file(path: str, content: str, overwrite: bool = False) -> str:
    """写入沙箱工作目录内的文本文件，默认不覆盖已有文件；要求同路径先读后写。"""
    try:
        abs_path = resolve_workspace_path(path)

        if abs_path not in _read_paths:
            return err(
                f"写入前必须先读取同一路径: {path}",
                "请先调用 read_file(path) 再调用 write_file(path, ...)。",
            )

        sandbox = await get_sandbox()
        await sandbox.files.write_files(
            [WriteEntry(path=abs_path, data=content, mode=644)]
        )

        return ok({"path": abs_path, "bytes": len(content), "overwrite": overwrite})
    except Exception as exc:
        return err(str(exc), "请确认路径在沙箱工作目录内，且目标文件可写。")


@tool
async def run_shell(
    command: str,
    timeout_sec: int = SHELL_TIMEOUT_SEC,
    max_output_chars: int = MAX_SHELL_OUTPUT_CHARS,
) -> str:
    """在沙箱中执行 shell 命令。"""
    try:
        sandbox = await get_sandbox()
        execution = await sandbox.commands.run(
            command,
            opts=RunCommandOpts(timeout=timedelta(seconds=timeout_sec)),
        )

        stdout = execution.logs.stdout[0].text if execution.logs.stdout else ""
        stderr = execution.logs.stderr[0].text if execution.logs.stderr else ""
        full_output = stdout + ("\n" + stderr if stderr else "")
        exit_code = execution.exit_code if hasattr(execution, "exit_code") else 0

        output, truncated = truncate_text(full_output, max_output_chars)

        return ok(
            {
                "command": command,
                "exit_code": exit_code,
                "output": output,
                "truncated": truncated,
            }
        )
    except Exception as exc:
        return err(str(exc), "请检查命令参数是否正确。")


TOOLS = [search_web, fetch_web, read_file, write_file, run_shell]
