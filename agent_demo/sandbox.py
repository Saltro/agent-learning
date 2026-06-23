"""Lazy OpenSandbox lifecycle helpers."""

from datetime import timedelta
from urllib.parse import urlparse

from opensandbox import Sandbox
from opensandbox.config.connection import ConnectionConfig

from .config import (
    SANDBOX_API_KEY,
    SANDBOX_API_URL,
    SANDBOX_IMAGE,
    SANDBOX_TIMEOUT_MIN,
    WORKSPACE_ROOT,
)

_sandbox: Sandbox | None = None


def build_connection_config() -> ConnectionConfig:
    parsed = urlparse(SANDBOX_API_URL)
    return ConnectionConfig(
        api_key=SANDBOX_API_KEY,
        domain=f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname,
        protocol=parsed.scheme,
        request_timeout=timedelta(seconds=300),
        use_server_proxy=True,
    )


async def create_sandbox() -> Sandbox | None:
    print(f"Sandbox - Create - image={SANDBOX_IMAGE}")
    try:
        sandbox = await Sandbox.create(
            SANDBOX_IMAGE,
            entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
            env={"PYTHON_VERSION": "3.11"},
            timeout=timedelta(minutes=SANDBOX_TIMEOUT_MIN),
            ready_timeout=timedelta(seconds=300),
            connection_config=build_connection_config(),
        )
        print(f"Sandbox - Ready - id={sandbox.id}")
        return sandbox
    except Exception as exc:
        print(f"Sandbox - Error - {exc}")
        print("Hint - 请确认 OpenSandbox 服务正在运行")
        return None


async def ensure_workspace(sandbox: Sandbox) -> None:
    try:
        await sandbox.commands.run(f"mkdir -p {WORKSPACE_ROOT}")
    except Exception as exc:
        print(f"Sandbox - Workspace init failed - {exc}")


async def get_sandbox() -> Sandbox:
    global _sandbox

    if _sandbox is not None:
        # 检查沙箱是否还活着，超时回收后需要重建
        try:
            await _sandbox.commands.run("echo ok", timeout=timedelta(seconds=5))
        except Exception:
            print("Sandbox - Expired - recreating")
            _sandbox = None

    if _sandbox is not None:
        return _sandbox

    sandbox = await create_sandbox()
    if sandbox is None:
        raise RuntimeError("沙箱创建失败，请确认 OpenSandbox 服务正在运行。")

    await ensure_workspace(sandbox)
    _sandbox = sandbox
    return _sandbox


async def cleanup_sandbox() -> None:
    global _sandbox

    if _sandbox is None:
        return

    print("\nSandbox - Cleanup")
    try:
        await _sandbox.kill()
        print("Sandbox - Destroyed")
    except Exception as exc:
        print(f"Sandbox - Cleanup failed - {exc}")
    finally:
        _sandbox = None
