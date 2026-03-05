from typing import Annotated, Literal, TypedDict, Any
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


llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)


class SubAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str


class MainAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    current_task: str
    subagent_output: str


def create_research_subagent():
    """创建研究子代理 - 负责网络搜索和信息收集"""
    tools = [search_web]
    research_llm = llm.bind_tools(tools)

    def research_node(state: SubAgentState):
        print("\n" + "=" * 40)
        print("🔬 [研究子代理] 启动")
        print("=" * 40)
        print(f"  任务: {state['task']}")
        response = research_llm.invoke(state["messages"])
        if response.tool_calls:
            print(
                f"  🔧 [研究子代理] 调用工具: {[tc['name'] for tc in response.tool_calls]}"
            )
        return {"messages": [response]}

    def should_continue(state: SubAgentState) -> Literal["research_tools", END]:
        last_message = state["messages"][-1]
        return "research_tools" if last_message.tool_calls else END

    tool_node = ToolNode(tools)
    graph = StateGraph(SubAgentState)
    graph.add_node("research_agent", research_node)
    graph.add_node("research_tools", tool_node)
    graph.add_edge(START, "research_agent")
    graph.add_conditional_edges("research_agent", should_continue)
    graph.add_edge("research_tools", "research_agent")

    return graph.compile()


def create_analysis_subagent():
    """创建分析子代理 - 负责数据处理和深度分析"""
    tools = [calculate]
    analysis_llm = llm.bind_tools(tools)

    def analysis_node(state: SubAgentState):
        print("\n" + "=" * 40)
        print("📊 [分析子代理] 启动")
        print("=" * 40)
        print(f"  任务: {state['task']}")
        response = analysis_llm.invoke(state["messages"])
        if response.tool_calls:
            print(
                f"  🔧 [分析子代理] 调用工具: {[tc['name'] for tc in response.tool_calls]}"
            )
        return {"messages": [response]}

    def should_continue(state: SubAgentState) -> Literal["analysis_tools", END]:
        last_message = state["messages"][-1]
        return "analysis_tools" if last_message.tool_calls else END

    tool_node = ToolNode(tools)
    graph = StateGraph(SubAgentState)
    graph.add_node("analysis_agent", analysis_node)
    graph.add_node("analysis_tools", tool_node)
    graph.add_edge(START, "analysis_agent")
    graph.add_conditional_edges("analysis_agent", should_continue)
    graph.add_edge("analysis_tools", "analysis_agent")

    return graph.compile()


research_subagent = create_research_subagent()
analysis_subagent = create_analysis_subagent()


def router(
    state: MainAgentState,
) -> Literal["call_research", "call_analysis", "direct_response"]:
    """主代理路由 - 决定调用哪个子代理"""
    user_msg = state["messages"][-1].content.lower()
    print("\n" + "=" * 50)
    print("🎯 [主代理] 分析任务...")
    print("=" * 50)

    research_keywords = [
        "搜索",
        "查找",
        "研究",
        "最新",
        "新闻",
        "什么是",
        "介绍",
        "怎么",
    ]
    analysis_keywords = ["计算", "分析", "统计", "总和", "平均", "比较", "数据"]

    if any(k in user_msg for k in research_keywords):
        print("  → 路由到研究子代理")
        return "call_research"
    elif any(k in user_msg for k in analysis_keywords):
        print("  → 路由到分析子代理")
        return "call_analysis"
    else:
        print("  → 直接回答")
        return "direct_response"


def call_research_subagent(state: MainAgentState, config):
    """调用研究子代理"""
    task = state["messages"][-1].content
    result = research_subagent.invoke(
        {"messages": state["messages"], "task": task}, config=config
    )

    final_output = result["messages"][-1].content
    print("\n" + "=" * 40)
    print("✅ [研究子代理] 完成")
    print("=" * 40)

    return {
        "subagent_output": final_output,
        "messages": [("assistant", f"[研究子代理结果] {final_output}")],
    }


def call_analysis_subagent(state: MainAgentState, config):
    """调用分析子代理"""
    task = state["messages"][-1].content
    result = analysis_subagent.invoke(
        {"messages": state["messages"], "task": task}, config=config
    )

    final_output = result["messages"][-1].content
    print("\n" + "=" * 40)
    print("✅ [分析子代理] 完成")
    print("=" * 40)

    return {
        "subagent_output": final_output,
        "messages": [("assistant", f"[分析子代理结果] {final_output}")],
    }


def direct_response(state: MainAgentState):
    """直接回答"""
    print("💭 [主代理] 直接回答...")
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def synthesize(state: MainAgentState):
    """综合子代理结果"""
    if "subagent_output" in state and state["subagent_output"]:
        print("\n" + "=" * 50)
        print("📝 [主代理] 整理最终回答...")
        print("=" * 50)
        summary_prompt = f"请基于以下子代理的结果，给用户一个友好、清晰的总结回答：\n\n{state['subagent_output']}"
        response = llm.invoke([("user", summary_prompt)])
        return {"messages": [response]}
    return state


main_graph = StateGraph(MainAgentState)
main_graph.add_node("call_research", call_research_subagent)
main_graph.add_node("call_analysis", call_analysis_subagent)
main_graph.add_node("direct_response", direct_response)
main_graph.add_node("synthesize", synthesize)

main_graph.add_conditional_edges(START, router)
main_graph.add_edge("call_research", "synthesize")
main_graph.add_edge("call_analysis", "synthesize")
main_graph.add_edge("direct_response", END)
main_graph.add_edge("synthesize", END)

app = main_graph.compile()


if __name__ == "__main__":
    print("🤖 LangGraph Subagent 实际演示")
    print("=" * 60)
    print("架构: 主代理 → 路由 → [研究子代理 | 分析子代理] → 综合")
    print("=" * 60)
    print("\n试试问:")
    print("  1. 搜索最新的 AI 新闻")
    print("  2. 计算 25 * 4 + 10 / 2")
    print("  3. 你好")
    print("=" * 60 + "\n")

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
    for event in app.stream({"messages": [("user", query)]}, config=config):
        for node_name, value in event.items():
            if "messages" in value:
                msg = value["messages"][-1]
                if (
                    hasattr(msg, "content")
                    and msg.content
                    and not msg.content.startswith("[")
                    and node_name in ["direct_response", "synthesize"]
                ):
                    print("\n" + "=" * 60)
                    print("💡 最终回答:")
                    print("=" * 60)
                    print(msg.content)
