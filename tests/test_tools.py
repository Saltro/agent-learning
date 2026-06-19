import pytest

from agent_demo.config import WORKSPACE_ROOT
from agent_demo.tools import resolve_workspace_path, should_write_without_read


@pytest.mark.parametrize(
    ("input_path", "expected"),
    [
        ("notes/todo.txt", f"{WORKSPACE_ROOT}/notes/todo.txt"),
        ("./notes/../todo.txt", f"{WORKSPACE_ROOT}/todo.txt"),
        ("/tmp/result.txt", "/tmp/result.txt"),
        (f"{WORKSPACE_ROOT}/existing.txt", f"{WORKSPACE_ROOT}/existing.txt"),
    ],
)
def test_resolve_workspace_path_allows_workspace_and_tmp(input_path, expected):
    assert resolve_workspace_path(input_path) == expected


@pytest.mark.parametrize(
    "input_path",
    [
        "../outside.txt",
        "/etc/passwd",
        f"{WORKSPACE_ROOT}-other/file.txt",
        "/tmp-not-allowed/file.txt",
    ],
)
def test_resolve_workspace_path_rejects_outside_roots(input_path):
    with pytest.raises(ValueError, match="路径越界"):
        resolve_workspace_path(input_path)


def test_should_write_without_read_allows_previously_read_file_without_overwrite():
    abs_path = f"{WORKSPACE_ROOT}/existing.txt"

    can_write, implied_overwrite = should_write_without_read(
        abs_path,
        read_paths={abs_path},
        known_missing_paths=set(),
    )

    assert can_write is True
    assert implied_overwrite is False


def test_should_write_without_read_allows_known_missing_file_with_overwrite():
    abs_path = f"{WORKSPACE_ROOT}/new.txt"

    can_write, implied_overwrite = should_write_without_read(
        abs_path,
        read_paths=set(),
        known_missing_paths={abs_path},
    )

    assert can_write is True
    assert implied_overwrite is True


def test_should_write_without_read_blocks_unknown_file_state():
    abs_path = f"{WORKSPACE_ROOT}/unknown.txt"

    can_write, implied_overwrite = should_write_without_read(
        abs_path,
        read_paths=set(),
        known_missing_paths=set(),
    )

    assert can_write is False
    assert implied_overwrite is False
