import json

from agent_demo.ui import summarize_tool_result


def test_summarize_tool_result_non_json_compacts_prefix():
    content = "first line\n\nsecond\tline"

    summary = summarize_tool_result(content)

    assert summary == (
        "Unknown - Output tokens 5 - Output Prefix first line second line"
    )


def test_summarize_tool_result_search_results_use_first_title():
    content = json.dumps(
        {
            "ok": True,
            "results": [
                {"title": "OpenSandbox docs", "url": "https://example.com/docs"},
                {"title": "Other result"},
            ],
        }
    )

    summary = summarize_tool_result(content)

    assert summary.startswith("Success - Output tokens ")
    assert summary.endswith(" - Output Prefix results=2; first=OpenSandbox docs")


def test_summarize_tool_result_exit_code_overrides_ok_status():
    content = json.dumps(
        {
            "ok": True,
            "command": "python -m pytest",
            "exit_code": 2,
            "output": "collection failed",
        }
    )

    summary = summarize_tool_result(content)

    assert summary.startswith("Failed - Output tokens ")
    assert summary.endswith(" - Output Prefix command=python -m pytest; exit_code=2")


def test_summarize_tool_result_uses_sorted_keys_when_no_better_prefix():
    summary = summarize_tool_result({"ok": True, "alpha": 1, "zeta": 2})

    assert summary.startswith("Success - Output tokens ")
    assert summary.endswith(" - Output Prefix keys=alpha, ok, zeta")


def test_summarize_tool_result_subagent():
    """Verify summarize_tool_result handles subagent output with task and summary."""
    content = json.dumps(
        {"ok": True, "task": "research topic X", "summary": "test summary"}
    )

    summary = summarize_tool_result(content)

    assert summary.startswith("Success - Output tokens ")
    # Subagent results fall through to the sorted-keys prefix since there's
    # no dedicated handler for "task"/"summary" keys.
    assert "keys=" in summary


def test_summarize_tool_result_ask_question():
    """Verify summarize_tool_result handles ask_question result (plain string, not JSON)."""
    # ask_question returns the user's answer directly as a string
    content = "user's answer"

    summary = summarize_tool_result(content)

    # Non-JSON content goes through the "Unknown" path
    assert summary.startswith("Unknown - Output tokens ")
