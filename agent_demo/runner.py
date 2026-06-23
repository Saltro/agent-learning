"""CLI runner and streaming loop."""

import argparse
import os
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langfuse.langchain import CallbackHandler
from langgraph.types import Command

from .approval import handle_interrupt, yolo_mode_var
from .conversations import (
    conversation_messages,
    conversation_path,
    load_conversation,
    new_conversation,
    safe_title,
    save_conversation,
)
from .graph import APP, AgentState
from .sandbox import cleanup_sandbox
from .stats import SessionStats
from .subagent import langfuse_enhancer_var
from .tracing import TraceRecorder, parse_tool_payload
from .tools import reset_read_paths
from .observability import GraphTracer, LangfuseEnhancer
from .ui import (
    ChatInput,
    print_conversation_history,
    print_conversations,
    print_full_conversation,
    print_help,
    print_stats_summary,
    print_tool_call,
    print_tool_result,
    print_turn_stats,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenSandbox + LangGraph Agent")
    subparsers = parser.add_subparsers(dest="command")

    new_parser = subparsers.add_parser("new", help="新建会话")
    new_parser.add_argument("--yolo", action="store_true", help="跳过所有人工审批（shell 命令直接执行）")

    subparsers.add_parser("list", help="列出历史会话")

    resume_parser = subparsers.add_parser("resume", help="继续历史会话")
    resume_parser.add_argument("conversation_id", help="会话 ID")
    resume_parser.add_argument("--yolo", action="store_true", help="跳过所有人工审批")

    show_parser = subparsers.add_parser("show", help="查看历史会话消息")
    show_parser.add_argument("conversation_id", help="会话 ID")

    parser.set_defaults(command="new", yolo=False)
    return parser.parse_args()


def build_langfuse_handler() -> CallbackHandler | None:
    import os

    handler = (
        CallbackHandler()
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
        else None
    )
    if handler:
        print("Langfuse - Enabled")
    else:
        print("Langfuse - Disabled")
    return handler


def append_user_message(conversation: dict[str, Any], user_input: str) -> None:
    messages = conversation_messages(conversation)
    messages.append(HumanMessage(content=user_input))
    save_conversation(conversation, messages)


def announce(conversation: dict[str, Any]) -> None:
    print("\n开始执行\n")
    print(f"当前会话: {conversation['id']} | {conversation.get('title', '')}")
    if conversation.get("messages"):
        print("已恢复对话历史；沙箱按需新建，旧文件系统不会自动恢复。")
    print_help()


def _tool_name_by_id(tool_calls: dict[str, str], tool_message: ToolMessage) -> str:
    return tool_calls.get(getattr(tool_message, "tool_call_id", ""), "unknown")


async def run_turn(
    conversation: dict[str, Any],
    user_input: str,
    config: RunnableConfig,
    trace: TraceRecorder | None = None,
    langfuse_enhancer: LangfuseEnhancer | None = None,
    graph_tracer: GraphTracer | None = None,
    session_stats: SessionStats | None = None,
) -> list[BaseMessage]:
    history = conversation_messages(conversation)
    initial_state: AgentState = {"messages": history + [HumanMessage(content=user_input)]}
    if trace:
        trace.record(
            "user",
            conversation_id=conversation["id"],
            content=user_input,
        )
    if langfuse_enhancer and langfuse_enhancer.enabled:
        langfuse_enhancer.start_turn_trace(
            conversation["id"],
            user_input,
            metadata={"yolo_mode": yolo_mode_var.get()},
        )

    final_state: AgentState | None = None
    seen_tool_call_ids: set[str] = set()
    tool_names: dict[str, str] = {}
    answer_started = False
    last_node: str | None = None
    llm_started = False

    # 开始本轮统计
    if session_stats:
        session_stats.start_turn()
        if trace:
            session_stats.set_trace(trace)

    # 当前要传入 graph 的输入。首次为 initial_state，interrupt 恢复时为 Command(resume=...)。
    graph_input: AgentState | Command = initial_state

    while True:
        async for stream_mode, payload in APP.astream(
            graph_input,
            config=config,
            stream_mode=["messages", "values"],
        ):
            if stream_mode == "messages":
                chunk, _metadata = payload
                if isinstance(chunk, ToolMessage) or getattr(chunk, "type", None) == "tool":
                    continue
                content = getattr(chunk, "content", "")
                if not isinstance(content, str) or not content:
                    continue
                if not answer_started:
                    print("\n助手: ", end="", flush=True)
                    answer_started = True
                    # 首 token 到达，记录 TTFT
                    if session_stats and not llm_started:
                        session_stats.on_llm_start()
                        llm_started = True
                    if session_stats:
                        session_stats.on_first_token()
                print(content, end="", flush=True)
                continue

            state = payload
            final_state = state
            messages = state["messages"]
            last_message = messages[-1]

            # 追踪 LangGraph 节点执行
            current_node = "agent" if getattr(last_message, "tool_calls", None) or not isinstance(last_message, ToolMessage) else "tools"
            if graph_tracer is not None and last_node != current_node:
                if last_node is not None:
                    graph_tracer.exit_node()
                graph_tracer.enter_node(current_node)
                last_node = current_node

            if getattr(last_message, "tool_calls", None):
                if answer_started:
                    print()
                # 记录 LLM 调用结束（生成了 tool_calls）
                if session_stats and not llm_started:
                    session_stats.on_llm_start()
                    llm_started = True
                if session_stats:
                    session_stats.on_llm_message(last_message)
                for call in last_message.tool_calls:
                    call_id = call.get("id", "")
                    if call_id in seen_tool_call_ids:
                        continue
                    seen_tool_call_ids.add(call_id)
                    tool_names[call_id] = call.get("name", "unknown")
                    print_tool_call(call.get("name", "unknown"), call.get("args", {}))
                    if session_stats:
                        session_stats.on_tool_start(call_id, call.get("name", "unknown"))
                    if langfuse_enhancer:
                        langfuse_enhancer.start_tool_span(
                            call_id, call.get("name", "unknown"), call.get("args", {})
                        )
                    if trace:
                        trace.record(
                            "tool_call",
                            conversation_id=conversation["id"],
                            call_id=call_id,
                            name=call.get("name", "unknown"),
                            args=call.get("args", {}),
                        )
                answer_started = False
                continue

            if isinstance(last_message, ToolMessage):
                name = _tool_name_by_id(tool_names, last_message)
                print_tool_result(name, last_message.content)
                call_id = getattr(last_message, "tool_call_id", "")
                if session_stats:
                    session_stats.on_tool_end(call_id, name)
                if langfuse_enhancer:
                    p = parse_tool_payload(last_message.content)
                    langfuse_enhancer.end_tool_span(
                        call_id, p, bool(p.get("ok", True))
                    )
                if trace:
                    p = parse_tool_payload(last_message.content)
                    trace.record(
                        "tool_result",
                        conversation_id=conversation["id"],
                        call_id=call_id,
                        name=name,
                        ok=p.get("ok"),
                        payload=p,
                    )
                answer_started = False
                continue

        # 检查是否有 interrupt：graph 因 interrupt() 暂停后，state 中会出现 __interrupt__
        if final_state is not None and final_state.get("__interrupt__"):
            chat_input = ChatInput()
            interrupts = final_state["__interrupt__"]
            for intr in interrupts:
                interrupt_value = intr.value
                answer = await handle_interrupt(interrupt_value, chat_input)
                # 用 Command(resume=...) 恢复 graph 执行
                graph_input = Command(resume=answer)
                # 重置 answer_started，因为恢复后可能有新的输出
                answer_started = False
            continue

        # 没有 interrupt，graph 执行完毕
        break

    if graph_tracer is not None and last_node is not None:
        graph_tracer.exit_node()

    if final_state is None:
        raise RuntimeError("Graph 未返回最终状态")

    if answer_started:
        print()

    last_message = final_state["messages"][-1]
    final_content = getattr(last_message, "content", "")
    if trace and isinstance(final_content, str):
        trace.record(
            "assistant_final",
            conversation_id=conversation["id"],
            content=final_content,
        )

    # 结束本轮统计并输出摘要
    turn_stats = None
    if session_stats:
        # 如果还没标记 LLM 开始（纯文本回答，无 tool_calls），这里补记
        if not llm_started:
            session_stats.on_llm_start()
            llm_started = True
        turn_stats = session_stats.end_turn(final_state["messages"])
        print_turn_stats(turn_stats)
        # 上报 token 用量到 Langfuse
        if langfuse_enhancer and turn_stats:
            langfuse_enhancer.log_token_usage(
                turn_stats.token_usage.input_tokens,
                turn_stats.token_usage.output_tokens,
                turn_stats.turn_cost,
            )

    # 输出 LangGraph 执行路径
    if graph_tracer is not None:
        path = graph_tracer.execution_path()
        if path:
            print(f"\nGraph - Path - {graph_tracer.ascii_flowchart()}")
            if langfuse_enhancer:
                total_time = sum(s.duration for s in graph_tracer.steps)
                langfuse_enhancer.log_graph_path(path, total_time)

    return final_state["messages"]


async def chat_loop(conversation: dict[str, Any], yolo: bool = False) -> None:
    yolo_mode_var.set(yolo)
    langfuse_handler = build_langfuse_handler()
    langfuse_enhancer = LangfuseEnhancer(langfuse_handler) if langfuse_handler else None
    config = RunnableConfig(
        {"callbacks": [langfuse_handler]} if langfuse_handler else {}
    )
    # MemorySaver checkpointer 需要 thread_id 来隔离不同会话的状态
    config["configurable"] = {"thread_id": conversation["id"]}
    chat_input = ChatInput()
    reset_read_paths()
    graph_tracer = GraphTracer()
    session_stats = SessionStats()
    # 设置 contextvar，让 subagent 能访问到 langfuse_enhancer
    langfuse_enhancer_var.set(langfuse_enhancer)
    announce(conversation)

    try:
        while True:
            try:
                user_input = await chat_input.prompt()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not user_input:
                continue
            if user_input in {"/exit", "/quit"}:
                break
            if user_input == "/help":
                print_help()
                continue
            if user_input == "/history":
                print_conversation_history(conversation)
                continue
            if user_input == "/sessions":
                print_conversations()
                continue
            if user_input == "/graph":
                # 显示上一轮的 graph 执行路径
                path = graph_tracer.execution_path()
                if path:
                    print(f"\nGraph - Last Path - {graph_tracer.ascii_flowchart()}")
                else:
                    print("\nGraph - No execution recorded yet")
                continue
            if user_input == "/stats":
                # 显示当前会话累计统计
                print_stats_summary(session_stats.session_summary())
                continue
            if user_input == "/new":
                conversation = new_conversation()
                reset_read_paths()
                session_stats = SessionStats()
                announce(conversation)
                continue
            if user_input.startswith("/resume"):
                parts = user_input.split(maxsplit=1)
                if len(parts) != 2 or not parts[1].strip():
                    print("用法: /resume <conversation_id>")
                    continue
                target_id = parts[1].strip()
                try:
                    conversation = load_conversation(target_id)
                except FileNotFoundError as exc:
                    print(f"Error - {exc}")
                    continue
                reset_read_paths()
                session_stats = SessionStats()
                announce(conversation)
                continue

            if (
                not conversation.get("messages")
                and conversation.get("title") == "Untitled conversation"
            ):
                conversation["title"] = safe_title(user_input)

            try:
                trace_path = os.getenv("AGENT_TRACE_PATH")
                trace = TraceRecorder(trace_path) if trace_path else None
                graph_tracer.reset()
                messages = await run_turn(
                    conversation,
                    user_input,
                    config,
                    trace=trace,
                    langfuse_enhancer=langfuse_enhancer,
                    graph_tracer=graph_tracer,
                    session_stats=session_stats,
                )
                save_conversation(conversation, messages)
                print(f"Session - Saved - {conversation_path(conversation['id'])}")
            except Exception as exc:
                append_user_message(conversation, user_input)
                print(f"Error - 本轮执行失败: {exc}")
                print("Session - Saved user input for later debugging")
    finally:
        await cleanup_sandbox()
        if langfuse_enhancer:
            langfuse_enhancer.flush()


async def main() -> None:
    args = parse_args()

    if args.command == "list":
        print_conversations()
        return

    if args.command == "show":
        try:
            print_full_conversation(load_conversation(args.conversation_id))
        except FileNotFoundError as exc:
            print(f"Error - {exc}")
        return

    if args.command == "resume":
        try:
            conversation = load_conversation(args.conversation_id)
        except FileNotFoundError as exc:
            print(f"Error - {exc}")
            return
    else:
        conversation = new_conversation()

    await chat_loop(conversation, yolo=args.yolo)
