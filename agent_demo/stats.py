"""Token 统计、耗时统计和成本估算模块。

提供四个核心类：
- TokenCounter: 统计 LLM 调用的 token 用量（input/output/total）
- TurnTimer: 高精度计时（轮次总耗时、工具耗时、首 token 延迟）
- CostEstimator: 基于 token 用量和单价估算成本
- SessionStats: 聚合上述数据，输出每轮摘要和会话累计统计
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from .config import (
    DEFAULT_LLM_INPUT_COST_PER_1K,
    DEFAULT_LLM_OUTPUT_COST_PER_1K,
    LLM_INPUT_COST_PER_1K,
    LLM_OUTPUT_COST_PER_1K,
)
from .tracing import TraceRecorder


@dataclass
class TokenUsage:
    """单次 LLM 调用的 token 用量。"""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class TokenCounter:
    """Token 用量计数器。

    优先从 AIMessage.response_metadata['token_usage'] 提取（Azure OpenAI 格式），
    如果没有则用 len(content) // 4 粗略估算。
    """

    def __init__(self) -> None:
        self._turn_usage = TokenUsage()
        self._session_usage = TokenUsage()

    def extract_usage(self, message: BaseMessage) -> TokenUsage | None:
        """从 AIMessage 中提取 token 用量。

        Args:
            message: LLM 返回的消息对象

        Returns:
            TokenUsage 实例，如果无法提取则返回 None
        """
        if not isinstance(message, AIMessage):
            return None

        usage = None
        # 优先从 response_metadata 提取（Azure OpenAI 格式）
        metadata = getattr(message, "response_metadata", {}) or {}
        token_usage = metadata.get("token_usage")
        if token_usage:
            usage = TokenUsage(
                input_tokens=int(token_usage.get("prompt_tokens", 0)),
                output_tokens=int(token_usage.get("completion_tokens", 0)),
            )
        else:
            # 兜底：按 content 长度粗略估算（1 token ≈ 4 字符）
            content = getattr(message, "content", "")
            if isinstance(content, str) and content:
                estimated = max(1, len(content) // 4)
                usage = TokenUsage(output_tokens=estimated)

        return usage

    def record_llm_call(self, message: BaseMessage) -> TokenUsage | None:
        """记录一次 LLM 调用的 token 用量。

        Args:
            message: LLM 返回的 AIMessage

        Returns:
            本次记录的 TokenUsage，若提取失败则返回 None
        """
        usage = self.extract_usage(message)
        if usage is not None:
            self._turn_usage += usage
        return usage

    def end_turn(self) -> TokenUsage:
        """结束当前轮次，累计到会话总量并返回本轮用量。"""
        turn_usage = self._turn_usage
        self._session_usage += turn_usage
        self._turn_usage = TokenUsage()
        return turn_usage

    @property
    def turn_usage(self) -> TokenUsage:
        """当前轮次已累计的 token 用量。"""
        return self._turn_usage

    @property
    def session_usage(self) -> TokenUsage:
        """整个会话累计的 token 用量。"""
        return self._session_usage


@dataclass
class ToolTiming:
    """单次工具调用的计时信息。"""

    name: str
    duration: float  # 秒


class TurnTimer:
    """高精度计时器。

    使用 time.perf_counter() 实现高精度计时，统计：
    - 每轮对话总耗时
    - 每个工具调用的耗时
    - LLM 首 token 延迟（time-to-first-token）
    """

    def __init__(self) -> None:
        self._turn_start: float | None = None
        self._turn_end: float | None = None
        self._llm_start: float | None = None
        self._first_token_time: float | None = None
        self._tool_starts: dict[str, float] = field(default_factory=dict)
        self._tool_timings: list[ToolTiming] = []
        self._session_tools_duration: float = 0.0
        self._session_turns_duration: float = 0.0
        self._turn_count: int = 0

    # ---- 轮次计时 ----

    def start_turn(self) -> None:
        """开始新一轮计时。"""
        self._turn_start = time.perf_counter()
        self._turn_end = None
        self._llm_start = None
        self._first_token_time = None
        self._tool_starts = {}
        self._tool_timings = []

    def end_turn(self) -> float:
        """结束当前轮次计时，返回本轮总耗时（秒）。"""
        if self._turn_start is None:
            return 0.0
        self._turn_end = time.perf_counter()
        duration = self._turn_end - self._turn_start
        self._session_turns_duration += duration
        self._turn_count += 1
        return duration

    # ---- LLM 计时 ----

    def start_llm(self) -> None:
        """记录 LLM 调用开始时间。"""
        self._llm_start = time.perf_counter()

    def record_first_token(self) -> float | None:
        """记录首 token 到达时间，返回首 token 延迟（秒）。

        多次调用仅第一次有效。
        """
        if self._first_token_time is not None or self._llm_start is None:
            return self.ttft
        self._first_token_time = time.perf_counter()
        return self._first_token_time - self._llm_start

    @property
    def ttft(self) -> float | None:
        """首 token 延迟（秒），未记录则返回 None。"""
        if self._first_token_time is None or self._llm_start is None:
            return None
        return self._first_token_time - self._llm_start

    @property
    def llm_duration(self) -> float:
        """本轮 LLM 总耗时（从首次 LLM 开始到轮次结束）。"""
        if self._llm_start is None or self._turn_end is None:
            return 0.0
        return self._turn_end - self._llm_start

    # ---- 工具计时 ----

    def start_tool(self, tool_call_id: str, name: str) -> None:
        """记录工具调用开始。"""
        self._tool_starts[tool_call_id] = time.perf_counter()

    def end_tool(self, tool_call_id: str, name: str) -> float:
        """记录工具调用结束，返回耗时（秒）。"""
        start = self._tool_starts.pop(tool_call_id, None)
        if start is None:
            return 0.0
        duration = time.perf_counter() - start
        self._tool_timings.append(ToolTiming(name=name, duration=duration))
        self._session_tools_duration += duration
        return duration

    @property
    def turn_tools_duration(self) -> float:
        """本轮所有工具调用的总耗时（秒）。"""
        return sum(t.duration for t in self._tool_timings)

    @property
    def turn_duration(self) -> float:
        """本轮总耗时（秒），未结束则返回已用时间。"""
        if self._turn_start is None:
            return 0.0
        end = self._turn_end or time.perf_counter()
        return end - self._turn_start

    @property
    def session_tools_duration(self) -> float:
        """会话累计工具调用耗时（秒）。"""
        return self._session_tools_duration

    @property
    def session_turns_duration(self) -> float:
        """会话累计轮次耗时（秒）。"""
        return self._session_turns_duration

    @property
    def turn_count(self) -> int:
        """已完成的轮次数。"""
        return self._turn_count


class CostEstimator:
    """成本估算器。

    从环境变量读取单价，默认值：
    - LLM_INPUT_COST_PER_1K: 0.00015 美元 / 1k tokens
    - LLM_OUTPUT_COST_PER_1K: 0.0006 美元 / 1k tokens
    """

    def __init__(
        self,
        input_cost_per_1k: float | None = None,
        output_cost_per_1k: float | None = None,
    ) -> None:
        self.input_cost_per_1k = input_cost_per_1k or LLM_INPUT_COST_PER_1K
        self.output_cost_per_1k = output_cost_per_1k or LLM_OUTPUT_COST_PER_1K
        self._session_cost: float = 0.0

    def calculate(self, usage: TokenUsage) -> float:
        """计算指定 token 用量对应的成本（美元）。"""
        input_cost = (usage.input_tokens / 1000.0) * self.input_cost_per_1k
        output_cost = (usage.output_tokens / 1000.0) * self.output_cost_per_1k
        return input_cost + output_cost

    def record_turn_cost(self, usage: TokenUsage) -> float:
        """记录一轮的成本，返回本轮成本（美元）。"""
        cost = self.calculate(usage)
        self._session_cost += cost
        return cost

    @property
    def session_cost(self) -> float:
        """会话累计成本（美元）。"""
        return self._session_cost


@dataclass
class TurnStats:
    """单轮统计摘要。"""

    turn_number: int
    turn_duration: float
    llm_duration: float
    tools_duration: float
    ttft: float | None
    token_usage: TokenUsage
    turn_cost: float
    session_cost: float


class SessionStats:
    """会话统计汇总器。

    聚合 TokenCounter、TurnTimer、CostEstimator 的数据，
    每轮结束后输出摘要，并支持 /stats 命令查看累计统计。
    """

    def __init__(self) -> None:
        self.token_counter = TokenCounter()
        self.timer = TurnTimer()
        self.cost_estimator = CostEstimator()
        self._trace: TraceRecorder | None = None

    def set_trace(self, trace: TraceRecorder | None) -> None:
        """设置 TraceRecorder 用于记录统计数据。"""
        self._trace = trace

    # ---- 轮次生命周期 ----

    def start_turn(self) -> None:
        """开始新一轮统计。"""
        self.timer.start_turn()

    def end_turn(self, final_messages: list[BaseMessage]) -> TurnStats:
        """结束当前轮次，汇总统计数据。

        Args:
            final_messages: 本轮结束后的完整消息列表，用于提取最后一条 AIMessage 的 token 用量

        Returns:
            TurnStats 本轮统计摘要
        """
        # 从最后一条 AIMessage 提取 token 用量
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage):
                self.token_counter.record_llm_call(msg)
                break

        # 结束计时和 token 统计
        turn_duration = self.timer.end_turn()
        turn_usage = self.token_counter.end_turn()
        turn_cost = self.cost_estimator.record_turn_cost(turn_usage)

        stats = TurnStats(
            turn_number=self.timer.turn_count,
            turn_duration=turn_duration,
            llm_duration=self.timer.llm_duration,
            tools_duration=self.timer.turn_tools_duration,
            ttft=self.timer.ttft,
            token_usage=turn_usage,
            turn_cost=turn_cost,
            session_cost=self.cost_estimator.session_cost,
        )

        # 记录到 trace
        if self._trace:
            self._trace.record(
                "turn_stats",
                conversation_id=None,  # 调用方会在 record 时补充
                turn_number=stats.turn_number,
                turn_duration=round(stats.turn_duration, 3),
                llm_duration=round(stats.llm_duration, 3),
                tools_duration=round(stats.tools_duration, 3),
                ttft=round(stats.ttft, 3) if stats.ttft is not None else None,
                input_tokens=stats.token_usage.input_tokens,
                output_tokens=stats.token_usage.output_tokens,
                total_tokens=stats.token_usage.total_tokens,
                turn_cost=round(stats.turn_cost, 6),
                session_cost=round(stats.session_cost, 6),
            )

        return stats

    # ---- 事件钩子 ----

    def on_llm_start(self) -> None:
        """LLM 调用开始时调用。"""
        self.timer.start_llm()

    def on_first_token(self) -> None:
        """首 token 到达时调用。"""
        self.timer.record_first_token()

    def on_tool_start(self, tool_call_id: str, name: str) -> None:
        """工具调用开始时调用。"""
        self.timer.start_tool(tool_call_id, name)

    def on_tool_end(self, tool_call_id: str, name: str) -> None:
        """工具调用结束时调用。"""
        self.timer.end_tool(tool_call_id, name)

    def on_llm_message(self, message: BaseMessage) -> None:
        """LLM 返回完整消息时调用，用于记录 token 用量。"""
        self.token_counter.record_llm_call(message)

    # ---- 累计统计 ----

    def session_summary(self) -> dict[str, Any]:
        """返回会话累计统计摘要。"""
        usage = self.token_counter.session_usage
        return {
            "turns": self.timer.turn_count,
            "total_duration": round(self.timer.session_turns_duration, 3),
            "tools_duration": round(self.timer.session_tools_duration, 3),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
            "total_cost": round(self.cost_estimator.session_cost, 6),
            "input_cost_per_1k": self.cost_estimator.input_cost_per_1k,
            "output_cost_per_1k": self.cost_estimator.output_cost_per_1k,
        }
