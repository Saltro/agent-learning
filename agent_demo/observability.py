"""增强的可观测性模块：Langfuse trace 增强 + LangGraph 执行路径追踪。

提供比默认 CallbackHandler 更丰富的观测数据：
- 工具调用耗时和结果的手动上报
- 子代理执行作为独立 span
- Token 用量和成本估算
- LangGraph 节点执行路径追踪
- 自定义 metadata 和标签
"""

import time
from dataclasses import dataclass, field
from typing import Any

from .config import (
    LLM_INPUT_COST_PER_1K,
    LLM_OUTPUT_COST_PER_1K,
    OPENAI_MODEL,
)


# ---------- LangGraph 执行路径追踪 ----------

@dataclass
class GraphStep:
    """LangGraph 单步执行记录。"""
    node: str
    timestamp: float
    duration: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class GraphTracer:
    """追踪 LangGraph 的节点执行路径，用于可视化和调试。

    记录每个节点的进入/退出时间，以及节点间的流转关系。
    每轮对话结束后可以生成 ASCII 流程图。
    """

    def __init__(self) -> None:
        self.steps: list[GraphStep] = []
        self._current_node: str | None = None
        self._node_start_time: float | None = None

    def enter_node(self, node: str, metadata: dict[str, Any] | None = None) -> None:
        """进入节点时调用。"""
        now = time.perf_counter()
        if self._current_node is not None and self._node_start_time is not None:
            self.steps.append(GraphStep(
                node=self._current_node,
                timestamp=self._node_start_time,
                duration=now - self._node_start_time,
            ))
        self._current_node = node
        self._node_start_time = now

    def exit_node(self, metadata: dict[str, Any] | None = None) -> None:
        """退出当前节点时调用。"""
        if self._current_node is None or self._node_start_time is None:
            return
        now = time.perf_counter()
        self.steps.append(GraphStep(
            node=self._current_node,
            timestamp=self._node_start_time,
            duration=now - self._node_start_time,
            metadata=metadata or {},
        ))
        self._current_node = None
        self._node_start_time = None

    def execution_path(self) -> list[str]:
        """返回节点执行序列（去重连续重复）。"""
        path: list[str] = []
        for step in self.steps:
            if not path or path[-1] != step.node:
                path.append(step.node)
        return path

    def ascii_flowchart(self) -> str:
        """生成 ASCII 流程图。

        示例输出：
            START → agent → tools → agent → tools → agent → END
                              0.8s    1.2s    0.7s    0.3s
        """
        path = self.execution_path()
        if not path:
            return "(no graph execution recorded)"

        nodes = ["START"] + path + ["END"]
        arrows = []
        for i in range(len(nodes) - 1):
            arrows.append(" → ")

        flow_line = "".join(
            node + arrow for node, arrow in zip(nodes, arrows)
        ) + nodes[-1]

        if len(self.steps) >= len(path):
            time_line_parts = []
            for i, step in enumerate(self.steps[:len(path)]):
                node_len = len(nodes[i])
                arrow_len = len(arrows[i])
                time_str = f"{step.duration:.1f}s"
                padding = (node_len + arrow_len - len(time_str)) // 2
                time_line_parts.append(" " * (node_len + padding) + time_str)
            time_line = "".join(time_line_parts)
            return f"{flow_line}\n{time_line}"

        return flow_line

    def reset(self) -> None:
        """重置追踪器，用于新一轮对话。"""
        self.steps.clear()
        self._current_node = None
        self._node_start_time = None


# ---------- Langfuse 增强 ----------

class LangfuseEnhancer:
    """Langfuse trace 增强器。

    在默认 CallbackHandler 基础上，补充上报：
    - 工具调用的详细结果和耗时
    - 子代理执行作为独立 span
    - Token 用量和成本估算
    - 会话级 metadata 和标签

    使用 handler.client（Langfuse 实例）的 API 手动创建 span/event，
    通过 trace_context 关联到 CallbackHandler 自动创建的 trace。
    """

    def __init__(self, handler: Any | None = None) -> None:
        self._handler = handler
        self._tool_spans: dict[str, Any] = {}
        self._subagent_spans: dict[str, Any] = {}

    @property
    def enabled(self) -> bool:
        return self._handler is not None and getattr(self._handler, "client", None) is not None

    def _client(self) -> Any | None:
        """获取 Langfuse client 实例。"""
        if not self.enabled:
            return None
        return self._handler.client

    def _trace_context(self) -> dict[str, str] | None:
        """获取当前 trace 的 context，用于关联手动创建的 span/event。"""
        trace_id = getattr(self._handler, "last_trace_id", None)
        if trace_id:
            return {"trace_id": trace_id}
        return None

    def start_turn_trace(
        self,
        conversation_id: str,
        user_input: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """开始新一轮 trace，设置会话级 metadata。"""
        if not self.enabled:
            return
        try:
            # 用 create_event 上报轮次开始信息（即时上报，无需 end）
            ctx = self._trace_context()
            client = self._client()
            if client and ctx:
                client.create_event(
                    trace_context=ctx,
                    name="turn_start",
                    input={"user_input": user_input[:200]},
                    metadata={
                        "conversation_id": conversation_id,
                        "model": OPENAI_MODEL,
                        "yolo_mode": metadata.get("yolo_mode") if metadata else None,
                    },
                )
        except Exception:
            pass

    def start_tool_span(
        self,
        call_id: str,
        name: str,
        args: dict[str, Any],
    ) -> None:
        """开始工具调用 span，记录开始时间。"""
        if not self.enabled:
            return
        client = self._client()
        ctx = self._trace_context()
        if client is None or ctx is None:
            return
        try:
            span = client.start_span(
                trace_context=ctx,
                name=f"tool:{name}",
                input=args,
                metadata={"tool_call_id": call_id},
            )
            self._tool_spans[call_id] = (span, time.perf_counter())
        except Exception:
            pass

    def end_tool_span(
        self,
        call_id: str,
        result: dict[str, Any],
        ok: bool,
    ) -> None:
        """结束工具调用 span，上报结果和耗时。"""
        if call_id not in self._tool_spans:
            return
        span, start_time = self._tool_spans.pop(call_id)
        try:
            duration = time.perf_counter() - start_time
            span.end(
                output=result,
                metadata={
                    "duration_ms": int(duration * 1000),
                    "success": ok,
                },
                level="ERROR" if not ok else "DEFAULT",
            )
        except Exception:
            pass

    def start_subagent_span(self, task: str, context: str = "") -> str:
        """开始子代理 span，返回 span_id。"""
        if not self.enabled:
            return ""
        client = self._client()
        ctx = self._trace_context()
        if client is None or ctx is None:
            return ""
        try:
            span_id = f"subagent-{int(time.time() * 1000)}"
            span = client.start_span(
                trace_context=ctx,
                name="subagent",
                input={"task": task, "context": context},
                metadata={"span_id": span_id},
            )
            self._subagent_spans[span_id] = (span, time.perf_counter())
            return span_id
        except Exception:
            return ""

    def end_subagent_span(self, span_id: str, summary: str, success: bool = True) -> None:
        """结束子代理 span。"""
        if span_id not in self._subagent_spans:
            return
        span, start_time = self._subagent_spans.pop(span_id)
        try:
            duration = time.perf_counter() - start_time
            span.end(
                output={"summary": summary},
                metadata={
                    "duration_ms": int(duration * 1000),
                    "success": success,
                },
            )
        except Exception:
            pass

    def log_token_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None = None,
    ) -> None:
        """上报 token 用量和成本估算作为 trace event。"""
        if not self.enabled:
            return
        client = self._client()
        ctx = self._trace_context()
        if client is None or ctx is None:
            return
        try:
            if cost_usd is None:
                cost_usd = (
                    input_tokens / 1000 * LLM_INPUT_COST_PER_1K
                    + output_tokens / 1000 * LLM_OUTPUT_COST_PER_1K
                )
            client.create_event(
                trace_context=ctx,
                name="token_usage",
                metadata={
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "cost_usd": round(cost_usd, 6),
                    "input_cost_per_1k": LLM_INPUT_COST_PER_1K,
                    "output_cost_per_1k": LLM_OUTPUT_COST_PER_1K,
                },
            )
        except Exception:
            pass

    def log_graph_path(self, path: list[str], total_time: float) -> None:
        """上报 LangGraph 执行路径。"""
        if not self.enabled:
            return
        client = self._client()
        ctx = self._trace_context()
        if client is None or ctx is None:
            return
        try:
            client.create_event(
                trace_context=ctx,
                name="graph_execution",
                metadata={
                    "path": path,
                    "total_time_s": round(total_time, 2),
                    "step_count": len(path),
                },
            )
        except Exception:
            pass

    def flush(self) -> None:
        """强制 flush Langfuse 数据。"""
        if not self.enabled:
            return
        try:
            self._handler.client.flush()
        except Exception:
            pass
