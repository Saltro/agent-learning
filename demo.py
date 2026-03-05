from typing import Annotated, Literal, TypedDict

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from tavily import TavilyClient
import os
from dotenv import load_dotenv
from langfuse.callback import CallbackHandler

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def search_web(query: str):
    """搜索网络获取最新信息"""
    print(f"🔍 [搜索工具] 正在搜索: {query}")
    response = tavily.search(query=query, max_results=3)
    result = "\n\n".join(
        [
            f"[{i + 1}] {r['title']}\n{r['content']}"
            for i, r in enumerate(response["results"])
        ]
    )
    print(f"✅ [搜索工具] 找到 {len(response['results'])} 条结果")
    return result


tools = [search_web]
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
).bind_tools(tools)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def agent_node(state: AgentState):
    print("🤖 [Agent] 正在思考...")
    response = llm.invoke(state["messages"])
    if response.tool_calls:
        print(f"🔧 [Agent] 决定调用工具: {[tc['name'] for tc in response.tool_calls]}")
        for tc in response.tool_calls:
            print(f"   参数: {tc['args']}")
    else:
        print(f"💭 [Agent] 思考: {[response.content]}")
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", END]:
    last_message = state["messages"][-1]
    return "tools" if last_message.tool_calls else END


tool_node = ToolNode(tools)

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue)
graph.add_edge("tools", "agent")

app = graph.compile()


if __name__ == "__main__":
    query = input("你想了解什么? ")
    print("\n" + "=" * 50)
    print("🚀 开始运行...")
    print("=" * 50 + "\n")

    # Initialize Langfuse handler
    langfuse_handler = CallbackHandler() if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY") else None
    if langfuse_handler:
        print("✅ Langfuse 监控已启用")
    else:
        print("⚠️ 未检测到 Langfuse 配置，监控已禁用")

    step = 1
    config = {"callbacks": [langfuse_handler]} if langfuse_handler else {}
    for event in app.stream({"messages": [("user", query)]}, config=config):
        print(f"\n--- 步骤 {step} ---")
        step += 1
        for node_name, value in event.items():
            print(f"\n📍 当前节点: {node_name}")
            if "messages" in value:
                msg = value["messages"][-1]
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    continue
                if hasattr(msg, "content") and msg.content:
                    if node_name == "tools":
                        print("📄 [工具返回结果]")
                        content = (
                            msg.content[:500] + "..."
                            if len(msg.content) > 500
                            else msg.content
                        )
                        print(content)
                    else:
                        print("\n" + "=" * 50)
                        print("💡 最终回答:")
                        print("=" * 50)
                        print(msg.content)
