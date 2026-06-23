"""LangGraph wiring for the demo agent."""

import os
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import SecretStr

from .tools import TOOLS

SYSTEM_PROMPT = """你是一个使用工具完成任务的 AI 助手。
你的文件操作和命令执行都在远程 OpenSandbox 沙箱环境中运行，不会影响用户本地文件系统。

可用工具：
- search_web: 搜索网络，返回多个候选结果、URL 和每条结果的短摘要。
- fetch_web: 读取指定 URL 的完整正文。推荐先 search_web 找 URL，再 fetch_web 精读页面。
- read_file: 读取沙箱工作目录内文本文件。
- write_file: 写入沙箱工作目录内文本文件。新文件可以直接创建；覆盖已有文件前必须先读取同一路径。
- run_shell: 在沙箱工作目录中执行 shell 命令，返回 exit_code 和输出摘要。

关键约束：
- 所有文件操作和命令执行都在沙箱中进行，沙箱工作目录为 /home/user/workspace。
- 新建文件可以直接 write_file；覆盖已有文件前必须先读取同一路径文件（read_file -> write_file 同路径）。
- 搜索结果不等于完整网页；需要网页全文时主动调用 fetch_web。
- 用自然语言给用户解释结论，必要时说明用过的工具和依据。
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,
)

llm_with_tools = llm.bind_tools(TOOLS)


async def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "end"


tool_node = ToolNode(TOOLS)

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")

APP = graph.compile(checkpointer=MemorySaver())
