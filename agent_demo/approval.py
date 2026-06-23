"""Human-in-the-loop 基础设施。

提供 yolo 模式开关和 interrupt 处理函数，供 runner 和 tools 使用。
LangGraph 的 interrupt() 机制要求 graph 编译时带 checkpointer，
interrupt 发生后通过 Command(resume=value) 恢复执行。
"""

import contextvars
from typing import Any

from .ui import ChatInput, print_ask_question, print_shell_approval

# 全局 yolo 模式开关。为 True 时跳过所有人工审批。
yolo_mode_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "yolo_mode", default=False
)


async def handle_interrupt(interrupt_value: dict[str, Any], chat_input: ChatInput) -> Any:
    """根据 interrupt 类型分发到对应的处理函数，返回用户输入。"""
    interrupt_type = interrupt_value.get("type", "")
    if interrupt_type == "ask_question":
        return await _handle_ask_question(interrupt_value, chat_input)
    if interrupt_type == "shell_approval":
        return await _handle_shell_approval(interrupt_value, chat_input)
    # 未知类型：直接让用户自由输入
    print(f"\n[Agent 请求输入] {interrupt_value}")
    return await chat_input.prompt()


async def _handle_ask_question(value: dict[str, Any], chat_input: ChatInput) -> str:
    """处理 ask_question 类型的 interrupt：显示问题，收集用户回答。"""
    question = value.get("question", "")
    options = value.get("options", [])
    print_ask_question(question, options)

    if options:
        print("  输入选项编号或直接输入你的回答：")
    user_input = await chat_input.prompt()

    # 如果用户输入的是选项编号，转换为选项文本
    if options and user_input.isdigit():
        idx = int(user_input) - 1
        if 0 <= idx < len(options):
            return options[idx]

    return user_input


async def _handle_shell_approval(value: dict[str, Any], chat_input: ChatInput) -> str:
    """处理 shell_approval 类型的 interrupt：显示命令，等待用户审批。

    返回值：
    - "approve" — 批准执行
    - "reject" — 拒绝执行
    - str — 用户编辑后的命令
    """
    command = value.get("command", "")
    print_shell_approval(command)

    while True:
        response = await chat_input.prompt_approval()
        if response in ("y", "yes", "approve"):
            return "approve"
        if response in ("n", "no", "reject"):
            return "reject"
        if response in ("e", "edit"):
            edited = await chat_input.prompt_edit(command)
            if edited:
                return edited
            continue
        # 其他输入视为拒绝
        return "reject"
