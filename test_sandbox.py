"""快速验证 OpenSandbox SDK 连通性"""
import asyncio
import os
from datetime import timedelta
from dotenv import load_dotenv
from opensandbox import Sandbox
from opensandbox.config.connection import ConnectionConfig
from opensandbox.models import WriteEntry

load_dotenv()

SANDBOX_API_URL = os.getenv("OPENSANDBOX_API_URL", "http://127.0.0.1:38080")
SANDBOX_API_KEY = os.getenv("OPENSANDBOX_API_KEY", "sandbox-dev-api-key")
SANDBOX_IMAGE = os.getenv(
    "OPENSANDBOX_IMAGE",
    "sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/code-interpreter:v1.1.0",
)


async def main():
    print(f"🔗 连接 OpenSandbox: {SANDBOX_API_URL}")
    print(f"📦 沙箱镜像: {SANDBOX_IMAGE}")

    # 1. 创建沙箱
    print("\n[1/5] 创建沙箱...")
    from urllib.parse import urlparse
    parsed = urlparse(SANDBOX_API_URL)
    connection_config = ConnectionConfig(
        api_key=SANDBOX_API_KEY,
        domain=f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname,
        protocol=parsed.scheme,
        request_timeout=timedelta(seconds=300),
        use_server_proxy=True,
    )
    try:
        sandbox = await Sandbox.create(
            SANDBOX_IMAGE,
            entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
            env={"PYTHON_VERSION": "3.11"},
            timeout=timedelta(minutes=10),
            ready_timeout=timedelta(seconds=300),
            connection_config=connection_config,
        )
        print("✅ 沙箱创建成功")
    except Exception as e:
        print(f"❌ 沙箱创建失败: {e}")
        return

    try:
        # 2. 执行命令
        print("\n[2/5] 执行 Shell 命令...")
        execution = await sandbox.commands.run("echo 'Hello from OpenSandbox!' && uname -a")
        stdout = execution.logs.stdout[0].text if execution.logs.stdout else ""
        print(f"✅ 输出: {stdout.strip()}")

        # 3. 创建工作目录
        print("\n[3/5] 创建工作目录...")
        await sandbox.commands.run("mkdir -p /home/user/workspace")

        # 4. 写文件
        print("\n[4/5] 写入文件...")
        await sandbox.files.write_files([
            WriteEntry(path="/home/user/workspace/test.txt", data="Hello from sandbox!", mode=644)
        ])
        print("✅ 文件写入成功")

        # 5. 读文件
        print("\n[5/5] 读取文件...")
        content = await sandbox.files.read_file("/home/user/workspace/test.txt")
        print(f"✅ 文件内容: {content}")

        print("\n🎉 所有测试通过！OpenSandbox SDK 工作正常。")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
    finally:
        # 清理
        print("\n🧹 清理沙箱...")
        try:
            await sandbox.kill()
            print("✅ 沙箱已销毁")
        except Exception as e:
            print(f"⚠️ 清理失败: {e}")


if __name__ == "__main__":
    asyncio.run(main())
