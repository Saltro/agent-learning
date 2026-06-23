"""子代理（subagent）工具：将复杂子任务委派给独立上下文的子代理执行。

子代理拥有自己的消息历史和工具调用轨迹，与主代理完全隔离。
完成后只返回简洁总结给主代理，避免子代理的详细工具调用占用主代理上下文。
执行过程中通过缩进+暗淡青色的 UI 区分子代理输出与主代理输出。
"""

import contextvars

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from .config import SUBAGENT_MAX_TURNS
from .json_utils import err, ok
from .tools import TOOLS as BASE_TOOLS
from .ui import (
    print_subagent_end,
    print_subagent_start,
    print_subagent_text,
    print_subagent_tool_call,
    print_subagent_tool_result,
)

# 用于在子代理中访问主代理的 LangfuseEnhancer
langfuse_enhancer_var: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "langfuse_enhancer", default=None
)

SUBAGENT_SYSTEM_PROMPT = """你是一个子代理，负责完成主代理委派给你的子任务。

关键要求：
- 专注完成指定的子任务，不要偏离主题。
- 完成后给出简洁的总结，不要输出冗长的过程描述。
- 你的总结会被返回给主代理，主代理只看到你的总结，不会看到你的工具调用细节。
- 因此，确保你的总结包含主代理需要的所有关键信息。
"""

# 子代理使用相同的工具，但排除 delegate_to_subagent 和 ask_question，
# 避免递归委派和子代理向用户提问（只有主代理可以和用户交互）。
SUBAGENT_TOOLS = [t for t in BASE_TOOLS if t.name not in ("delegate_to_subagent", "ask_question")]


async def run_subagent(task: str, context: str = "") -> str:
    """在独立上下文中运行子代理，返回结果摘要。

    子代理内部循环：LLM 调用 → 工具执行 → 重复，最多 SUBAGENT_MAX_TURNS 轮。
    执行过程中通过 UI 函数输出缩进+暗淡青色的进度信息。
    """
    from .graph import llm  # 复用主代理的 LLM 实例，避免重复创建

    # 获取 LangfuseEnhancer（如果主代理设置了）
    langfuse_enhancer = langfuse_enhancer_var.get()
    span_id = ""
    if langfuse_enhancer is not None and hasattr(langfuse_enhancer, "start_subagent_span"):
        span_id = langfuse_enhancer.start_subagent_span(task, context)

    llm_with_tools = llm.bind_tools(SUBAGENT_TOOLS)
    tool_node = ToolNode(SUBAGENT_TOOLS)

    messages: list = [SystemMessage(content=SUBAGENT_SYSTEM_PROMPT)]
    if context:
        messages.append(HumanMessage(content=f"背景信息:\n{context}\n\n任务:\n{task}"))
    else:
        messages.append(HumanMessage(content=task))

    print_subagent_start(task)

    success = True
    final_summary = ""

    try:
        turn = 0
        while True:
            turn += 1
            # 安全上限：即使不限制轮数，也防止无限循环
            if SUBAGENT_MAX_TURNS > 0 and turn > SUBAGENT_MAX_TURNS:
                break
            # 流式调用 LLM，逐 token 输出子代理的文本
            answer_started = False
            response_content = ""
            response = await llm_with_tools.ainvoke(messages)

            # 收集响应内容
            response_content = response.content or ""
            if response_content and not getattr(response, "tool_calls", None):
                # 子代理有文本输出且没有工具调用，显示文本
                print_subagent_text(f"  {response_content[:200]}")

            messages.append(response)

            if not getattr(response, "tool_calls", None):
                # 没有工具调用，子代理完成
                final_summary = response_content or ""
                print_subagent_end(final_summary)
                return final_summary

            # 显示子代理的工具调用
            for call in response.tool_calls:
                print_subagent_tool_call(call.get("name", "unknown"), call.get("args", {}))

            # 执行工具
            tool_results = await tool_node.ainvoke({"messages": messages})
            for msg in tool_results.get("messages", []):
                messages.append(msg)
                if isinstance(msg, ToolMessage):
                    print_subagent_tool_result(
                        msg.name or "unknown",
                        msg.content,
                    )

        # 达到最大轮数，返回最后一条 AI 消息
        last = messages[-1]
        if isinstance(last, AIMessage) and last.content:
            final_summary = last.content
            print_subagent_end(final_summary)
            return final_summary
        final_summary = "子代理达到最大轮数限制，未能完成任务。"
        success = False
        print_subagent_end(final_summary)
        return final_summary
    finally:
        if langfuse_enhancer is not None and span_id and hasattr(langfuse_enhancer, "end_subagent_span"):
            langfuse_enhancer.end_subagent_span(span_id, final_summary, success)
