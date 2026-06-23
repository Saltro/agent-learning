"""Runtime configuration for the demo agent."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SANDBOX_API_URL = os.getenv("OPENSANDBOX_API_URL", "http://127.0.0.1:38080")
SANDBOX_API_KEY = os.getenv("OPENSANDBOX_API_KEY", "sandbox-dev-api-key")
SANDBOX_IMAGE = os.getenv(
    "OPENSANDBOX_IMAGE",
    "sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/code-interpreter:v1.1.0",
)
SANDBOX_TIMEOUT_MIN = int(os.getenv("OPENSANDBOX_TIMEOUT_MIN", "10"))

WORKSPACE_ROOT = "/home/user/workspace"
CONVERSATION_DIR = Path(os.getenv("AGENT_CONVERSATION_DIR", ".agent_conversations"))
INPUT_HISTORY_PATH = Path(os.getenv("AGENT_INPUT_HISTORY", ".agent_input_history"))

MAX_FILE_CHARS = 10_000
MAX_SHELL_OUTPUT_CHARS = 8_000
SHELL_TIMEOUT_SEC = 30

WEB_SEARCH_RESULTS = 8
MAX_WEB_SNIPPET_CHARS = 1_000
MAX_WEB_CONTENT_CHARS = 16_000

SUBAGENT_MAX_TURNS = 0  # 0 表示不限制，由 LLM 自行决定何时完成

# ---- LLM 成本估算（美元 / 1k tokens）----
# 默认按 gpt-4o-mini 定价，可通过环境变量覆盖
DEFAULT_LLM_INPUT_COST_PER_1K = 0.00015
DEFAULT_LLM_OUTPUT_COST_PER_1K = 0.0006
LLM_INPUT_COST_PER_1K = float(
    os.getenv("LLM_INPUT_COST_PER_1K", str(DEFAULT_LLM_INPUT_COST_PER_1K))
)
LLM_OUTPUT_COST_PER_1K = float(
    os.getenv("LLM_OUTPUT_COST_PER_1K", str(DEFAULT_LLM_OUTPUT_COST_PER_1K))
)

# 当前使用的模型名
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
