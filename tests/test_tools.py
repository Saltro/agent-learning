import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from agent_demo.approval import yolo_mode_var
from agent_demo.config import WORKSPACE_ROOT
from agent_demo.subagent import SUBAGENT_TOOLS
from agent_demo.tools import resolve_workspace_path, should_write_without_read


@pytest.mark.parametrize(
    ("input_path", "expected"),
    [
        ("notes/todo.txt", f"{WORKSPACE_ROOT}/notes/todo.txt"),
        ("./notes/../todo.txt", f"{WORKSPACE_ROOT}/todo.txt"),
        ("/tmp/result.txt", "/tmp/result.txt"),
        (f"{WORKSPACE_ROOT}/existing.txt", f"{WORKSPACE_ROOT}/existing.txt"),
    ],
)
def test_resolve_workspace_path_allows_workspace_and_tmp(input_path, expected):
    assert resolve_workspace_path(input_path) == expected


@pytest.mark.parametrize(
    "input_path",
    [
        "../outside.txt",
        "/etc/passwd",
        f"{WORKSPACE_ROOT}-other/file.txt",
        "/tmp-not-allowed/file.txt",
    ],
)
def test_resolve_workspace_path_rejects_outside_roots(input_path):
    with pytest.raises(ValueError, match="路径越界"):
        resolve_workspace_path(input_path)


def test_should_write_without_read_allows_previously_read_file_without_overwrite():
    abs_path = f"{WORKSPACE_ROOT}/existing.txt"

    can_write, implied_overwrite = should_write_without_read(
        abs_path,
        read_paths={abs_path},
        known_missing_paths=set(),
    )

    assert can_write is True
    assert implied_overwrite is False


def test_should_write_without_read_allows_known_missing_file_with_overwrite():
    abs_path = f"{WORKSPACE_ROOT}/new.txt"

    can_write, implied_overwrite = should_write_without_read(
        abs_path,
        read_paths=set(),
        known_missing_paths={abs_path},
    )

    assert can_write is True
    assert implied_overwrite is True


def test_should_write_without_read_blocks_unknown_file_state():
    abs_path = f"{WORKSPACE_ROOT}/unknown.txt"

    can_write, implied_overwrite = should_write_without_read(
        abs_path,
        read_paths=set(),
        known_missing_paths=set(),
    )

    assert can_write is False
    assert implied_overwrite is False


def test_ask_question_interrupt_structure():
    """Verify ask_question calls interrupt with the expected structure."""
    with patch("agent_demo.tools.interrupt") as mock_interrupt:
        mock_interrupt.return_value = "user answer"

        from agent_demo.tools import ask_question

        asyncio.run(
            ask_question.ainvoke({"question": "Pick a color", "options": ["red", "blue"]})
        )

        mock_interrupt.assert_called_once()
        call_args = mock_interrupt.call_args[0][0]
        assert call_args["type"] == "ask_question"
        assert call_args["question"] == "Pick a color"
        assert call_args["options"] == ["red", "blue"]


def test_run_shell_skips_interrupt_in_yolo_mode():
    """Verify run_shell does not call interrupt when yolo_mode is True."""
    token = yolo_mode_var.set(True)
    try:
        with patch("agent_demo.tools.interrupt") as mock_interrupt, \
             patch("agent_demo.tools.get_sandbox") as mock_sandbox:
            # Mock sandbox to return a successful execution
            mock_execution = AsyncMock()
            mock_execution.logs.stdout = []
            mock_execution.logs.stderr = []
            mock_execution.exit_code = 0

            mock_sb = AsyncMock()
            mock_sb.commands.run = AsyncMock(return_value=mock_execution)
            mock_sandbox.return_value = mock_sb

            from agent_demo.tools import run_shell

            asyncio.run(run_shell.ainvoke({"command": "echo hello"}))

            mock_interrupt.assert_not_called()
    finally:
        yolo_mode_var.reset(token)


def test_subagent_tools_exclude_recursive():
    """Verify SUBAGENT_TOOLS excludes delegate_to_subagent and ask_question."""
    tool_names = {t.name for t in SUBAGENT_TOOLS}
    assert "delegate_to_subagent" not in tool_names
    assert "ask_question" not in tool_names
