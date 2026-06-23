"""Tests for the approval module (yolo mode and interrupt handling)."""

import asyncio

from agent_demo.approval import yolo_mode_var, handle_interrupt
from agent_demo.ui import ChatInput


class TestYoloModeVar:
    def test_yolo_mode_var_default_false(self):
        assert yolo_mode_var.get() is False

    def test_yolo_mode_var_set_and_get(self):
        token = yolo_mode_var.set(True)
        try:
            assert yolo_mode_var.get() is True
        finally:
            yolo_mode_var.reset(token)


class TestHandleInterrupt:
    def test_handle_ask_question_interrupt_with_options(self):
        chat_input = ChatInput.__new__(ChatInput)
        chat_input._session = None

        async def fake_prompt():
            return "1"

        chat_input.prompt = fake_prompt

        result = asyncio.run(
            handle_interrupt(
                {"type": "ask_question", "question": "Pick one", "options": ["alpha", "beta"]},
                chat_input,
            )
        )

        assert result == "alpha"

    def test_handle_ask_question_interrupt_free_input(self):
        chat_input = ChatInput.__new__(ChatInput)
        chat_input._session = None

        async def fake_prompt():
            return "Python"

        chat_input.prompt = fake_prompt

        result = asyncio.run(
            handle_interrupt(
                {"type": "ask_question", "question": "What language?", "options": ["Go", "Rust"]},
                chat_input,
            )
        )

        assert result == "Python"

    def test_handle_shell_approval_approve(self):
        chat_input = ChatInput.__new__(ChatInput)
        chat_input._session = None

        async def fake_prompt_approval():
            return "y"

        chat_input.prompt_approval = fake_prompt_approval

        result = asyncio.run(
            handle_interrupt(
                {"type": "shell_approval", "command": "rm -rf /tmp/test"},
                chat_input,
            )
        )

        assert result == "approve"

    def test_handle_shell_approval_reject(self):
        chat_input = ChatInput.__new__(ChatInput)
        chat_input._session = None

        async def fake_prompt_approval():
            return "n"

        chat_input.prompt_approval = fake_prompt_approval

        result = asyncio.run(
            handle_interrupt(
                {"type": "shell_approval", "command": "rm -rf /tmp/test"},
                chat_input,
            )
        )

        assert result == "reject"
