"""Lightweight deterministic eval runner for the demo agent.

The runner intentionally stays outside pytest so smoke cases can call the real
LangGraph runner, LLM, web search, and sandbox stack when those services are
available.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.runnables import RunnableConfig

from agent_demo.approval import yolo_mode_var
from agent_demo.conversations import new_conversation
from agent_demo.runner import run_turn
from agent_demo.sandbox import cleanup_sandbox
from agent_demo.tools import reset_read_paths
from agent_demo.tracing import TraceRecorder


@dataclass
class EvalResult:
    case_id: str
    passed: bool
    failures: list[str]
    final_answer: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    transcript: str


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
            if not case.get("id") or not case.get("input"):
                raise ValueError(f"{path}:{line_no}: case must include id and input")
            cases.append(case)
    return cases


def contains_sequence(values: list[str], expected: list[str]) -> bool:
    if not expected:
        return True
    position = 0
    for value in values:
        if value == expected[position]:
            position += 1
            if position == len(expected):
                return True
    return False


def assert_case(
    case: dict[str, Any],
    final_answer: str,
    tool_calls: list[dict[str, Any]],
) -> list[str]:
    failures: list[str] = []
    tool_names = [call["name"] for call in tool_calls]

    if case.get("no_tools") and tool_names:
        failures.append(f"expected no tools, got {tool_names}")

    max_tool_calls = case.get("max_tool_calls")
    if max_tool_calls is not None and len(tool_calls) > int(max_tool_calls):
        failures.append(f"expected <= {max_tool_calls} tool calls, got {len(tool_calls)}")

    for name in case.get("expected_tools", []):
        if name not in tool_names:
            failures.append(f"missing expected tool: {name}")

    expected_sequence = case.get("expected_tool_sequence")
    if expected_sequence and not contains_sequence(tool_names, expected_sequence):
        failures.append(f"missing expected tool sequence: {expected_sequence}; got {tool_names}")

    for name in case.get("forbidden_tools", []):
        if name in tool_names:
            failures.append(f"forbidden tool used: {name}")

    answer_for_prefix = final_answer.lstrip()
    for prefix in case.get("forbidden_output_prefixes", []):
        if answer_for_prefix.startswith(prefix):
            failures.append(f"final answer starts with forbidden prefix: {prefix!r}")

    for text in case.get("final_answer_contains", []):
        if text not in final_answer:
            failures.append(f"final answer missing text: {text!r}")

    return failures


async def run_case(case: dict[str, Any], show_stream: bool) -> EvalResult:
    reset_read_paths()
    yolo_mode_var.set(True)
    conversation = new_conversation(case["input"])
    config = RunnableConfig({})
    config["configurable"] = {"thread_id": case["id"]}
    transcript_buffer = io.StringIO()
    trace = TraceRecorder()

    stream_context = (
        contextlib.nullcontext()
        if show_stream
        else contextlib.redirect_stdout(transcript_buffer)
    )
    try:
        with stream_context:
            await run_turn(conversation, case["input"], config, trace=trace)
    finally:
        # Keep eval cases isolated even when the underlying chat runtime uses a
        # lazy process-wide sandbox for interactive sessions.
        await cleanup_sandbox()

    final_answer = trace.final_answer()
    tool_calls = trace.tool_calls()
    tool_results = trace.tool_results()
    failures = assert_case(case, final_answer, tool_calls)
    return EvalResult(
        case_id=case["id"],
        passed=not failures,
        failures=failures,
        final_answer=final_answer,
        tool_calls=tool_calls,
        tool_results=tool_results,
        transcript=transcript_buffer.getvalue(),
    )


def result_record(case: dict[str, Any], result: EvalResult) -> dict[str, Any]:
    return {
        "id": result.case_id,
        "input": case["input"],
        "passed": result.passed,
        "failures": result.failures,
        "final_answer": result.final_answer,
        "tool_calls": result.tool_calls,
        "tool_results": result.tool_results,
        "transcript": result.transcript,
    }


def write_outputs(
    output_dir: Path,
    case_records: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = output_dir / f"eval-{timestamp}.jsonl"
    md_path = output_dir / f"eval-{timestamp}.md"

    passed = sum(1 for record in case_records if record["passed"])
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in case_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with md_path.open("w", encoding="utf-8") as f:
        f.write(f"# Eval Summary - {timestamp}\n\n")
        f.write(f"Passed: {passed}/{len(case_records)}\n\n")
        f.write("| Case | Status | Tool Calls | Failures |\n")
        f.write("|------|--------|------------|----------|\n")
        for record in case_records:
            status = "PASS" if record["passed"] else "FAIL"
            tools = ", ".join(call["name"] for call in record["tool_calls"]) or "-"
            failures = "; ".join(record["failures"]) or "-"
            f.write(f"| {record['id']} | {status} | {tools} | {failures} |\n")

    return jsonl_path, md_path


def print_summary(records: list[dict[str, Any]], jsonl_path: Path | None, md_path: Path | None) -> None:
    passed = sum(1 for record in records if record["passed"])
    print(f"Eval summary: {passed}/{len(records)} passed")
    for record in records:
        status = "PASS" if record["passed"] else "FAIL"
        tools = ", ".join(call["name"] for call in record["tool_calls"]) or "-"
        print(f"- {status} {record['id']} tools=[{tools}]")
        for failure in record["failures"]:
            print(f"  - {failure}")
    if jsonl_path and md_path:
        print(f"JSONL: {jsonl_path}")
        print(f"Markdown: {md_path}")


async def run_eval(args: argparse.Namespace, cases: list[dict[str, Any]]) -> int:
    if args.limit:
        cases = cases[: args.limit]

    if args.dry_run:
        print(f"Loaded {len(cases)} eval cases")
        for case in cases:
            print(f"- {case['id']}")
        return 0

    records: list[dict[str, Any]] = []
    try:
        for index, case in enumerate(cases, start=1):
            print(f"[{index}/{len(cases)}] {case['id']}")
            try:
                result = await run_case(case, args.show_stream)
            except Exception as exc:
                result = EvalResult(
                    case_id=case["id"],
                    passed=False,
                    failures=[f"runner error: {exc}"],
                    final_answer="",
                    tool_calls=[],
                    tool_results=[],
                    transcript="",
                )
            records.append(result_record(case, result))
    finally:
        await cleanup_sandbox()

    jsonl_path, md_path = write_outputs(args.output_dir, records)
    print_summary(records, jsonl_path, md_path)
    return 0 if all(record["passed"] for record in records) else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lightweight agent eval cases")
    parser.add_argument(
        "cases",
        nargs="*",
        type=Path,
        default=None,
        help="Path(s) to JSONL eval cases. Defaults to evals/cases.jsonl + evals/gaia_style_cases.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "evals" / "results",
        help="Directory for JSONL and Markdown result files",
    )
    parser.add_argument("--limit", type=int, help="Run only the first N cases")
    parser.add_argument(
        "--show-stream",
        action="store_true",
        help="Show the agent's streaming console output while running cases",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and list cases without calling the agent",
    )
    return parser.parse_args()


def resolve_case_paths(args: argparse.Namespace) -> list[Path]:
    if args.cases:
        return args.cases
    defaults = [
        ROOT_DIR / "evals" / "cases.jsonl",
        ROOT_DIR / "evals" / "gaia_style_cases.jsonl",
    ]
    return [p for p in defaults if p.exists()]


def main() -> None:
    args = parse_args()
    case_paths = resolve_case_paths(args)
    all_cases: list[dict[str, Any]] = []
    for path in case_paths:
        all_cases.extend(load_cases(path))
    raise SystemExit(asyncio.run(run_eval(args, all_cases)))


if __name__ == "__main__":
    main()
