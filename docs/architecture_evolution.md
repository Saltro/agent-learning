# Agent 架构演进教程

> 从最简单的 LLM 调用，逐步演进到完整的 ReAct Agent。每个阶段都有完整可运行的代码、核心思想解释和演进对比。

## 总览

```mermaid
flowchart LR
    S0["阶段 0\n纯 LLM 调用"] --> S1["阶段 1\n对话记忆"]
    S1 --> S2["阶段 2\n工具绑定"]
    S2 --> S3["阶段 3\nLangGraph 循环"]
    S3 --> S4["阶段 4\n沙箱隔离"]
    S4 --> S5["阶段 5\n子代理 + 人机交互"]

    style S0 fill:#f9f,stroke:#333
    style S1 fill:#9f9,stroke:#333
    style S2 fill:#99f,stroke:#333
    style S3 fill:#ff9,stroke:#333
    style S4 fill:#f99,stroke:#333
    style S5 fill:#9ff,stroke:#333
```

---

## 阶段 0: 纯 LLM 调用

### 核心思想
直接调用大语言模型，输入问题，输出答案。这是所有 AI 应用的起点。

### 解决的问题
- 从零开始，建立与 LLM 的基本连接
- 理解 API 调用的基本模式

### 完整代码

```python
"""阶段 0: 纯 LLM 调用
最简单的 LLM 调用，没有工具，没有记忆。
"""

import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr

# 加载环境变量（OPENAI_API_KEY, OPENAI_BASE_URL 等）
load_dotenv()

# ---------- 1. 初始化 LLM ----------
# 使用 Azure OpenAI 配置，与项目保持一致
llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,  # 启用流式输出
)

# ---------- 2. 直接调用 ----------
# 最简单的调用方式：输入字符串，输出 AIMessage
response = llm.invoke("什么是 Agent？用一句话解释。")

# ---------- 3. 打印结果 ----------
# response 是一个 AIMessage 对象，content 属性是文本内容
print("回答:", response.content)
```

### 关键代码解释

- `AzureChatOpenAI`：LangChain 对 Azure OpenAI 的封装，统一了不同 LLM 提供商的接口
- `SecretStr`：Pydantic 提供的敏感字符串类型，避免 API Key 在日志中泄露
- `llm.invoke("问题")`：同步调用，阻塞等待完整响应
- `response.content`：LLM 返回的文本内容

### 局限性

| 问题 | 说明 |
|------|------|
| 没有记忆 | 每次调用都是独立的，无法进行多轮对话 |
| 不能访问外部信息 | LLM 的知识截止到训练日期，无法获取实时信息 |
| 不能执行操作 | 无法读写文件、运行命令、调用 API |
| 没有状态管理 | 完全无状态，出错后无法恢复 |

### 下一步要解决的问题
- 如何让 LLM 记住之前的对话？
- 如何让 LLM 可以调用外部工具？

### 演进对比表

| 维度 | 阶段 -1（无） | 阶段 0（纯 LLM） |
|------|--------------|-----------------|
| LLM 调用 | ❌ | ✅ 直接 invoke |
| 对话记忆 | ❌ | ❌ |
| 工具调用 | ❌ | ❌ |
| 状态管理 | ❌ | ❌ |
| 安全隔离 | ❌ | ❌ |
| 子代理 | ❌ | ❌ |
| 人机交互 | ❌ | ❌ |

---

## 阶段 1: 增加对话记忆

### 核心思想
用一个列表保存消息历史，每次调用 LLM 时把完整历史传进去。这就是多轮对话的本质。

### 解决的问题
- 阶段 0 中 LLM 无法记住之前说过的话
- 需要支持上下文连贯的多轮对话

### 完整代码

```python
"""阶段 1: 增加对话记忆
用 list 保存消息历史，每次传入完整历史进行多轮对话。
"""

import os
from dotenv import load_dotenv
from langchain_core.messages import (
    SystemMessage,    # 系统提示词，设定角色
    HumanMessage,     # 用户消息
    AIMessage,        # AI 回复消息
)
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr

load_dotenv()

llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,
)

# ---------- 1. 消息历史列表（核心！）----------
# 所有消息都存在这个列表里，每次调用都传入完整列表
messages = [
    # SystemMessage 设定 AI 的角色和行为准则
    SystemMessage(content="你是一个乐于助人的 AI 助手。回答要简洁明了。"),
]

# ---------- 2. 多轮对话循环 ----------
def chat(user_input: str) -> str:
    # 把用户消息加入历史
    messages.append(HumanMessage(content=user_input))
    
    # 传入完整历史调用 LLM
    response = llm.invoke(messages)
    
    # 把 AI 回复也加入历史
    messages.append(response)
    
    return response.content

# ---------- 3. 测试多轮对话 ----------
print("用户: 我喜欢吃苹果")
print("AI:", chat("我喜欢吃苹果"))
print()
print("用户: 我刚才说我喜欢吃什么？")
print("AI:", chat("我刚才说我喜欢吃什么？"))
print()
print("当前消息历史长度:", len(messages))
for i, msg in enumerate(messages):
    print(f"  [{i}] {type(msg).__name__}: {msg.content[:30]}...")
```

### 关键代码解释

- **消息类型系统**：LangChain 定义了三种核心消息类型
  - `SystemMessage`：系统提示，设定 AI 的角色、规则、输出格式等
  - `HumanMessage`：用户输入
  - `AIMessage`：AI 输出
- **历史列表**：`messages` 列表是唯一的状态存储，按时间顺序追加
- **完整传入**：每次 `invoke` 都传入完整的 `messages` 列表，LLM 据此理解上下文

### 局限性

| 问题 | 说明 |
|------|------|
| 上下文爆炸 | 消息列表会无限增长，最终超出 LLM 的上下文窗口限制 |
| 不能用工具 | 还是只能纯文本对话，无法执行任何实际操作 |
| 手动管理 | 需要手动 append 消息，容易出错 |
| 没有持久化 | 程序退出后历史就丢失了 |

### 下一步要解决的问题
- 如何让 LLM 主动决定调用工具？
- 如何管理工具调用的生命周期？

### 演进对比表

| 维度 | 阶段 0（纯 LLM） | 阶段 1（对话记忆） |
|------|-----------------|-------------------|
| LLM 调用 | ✅ 直接 invoke | ✅ 传入消息列表 |
| 对话记忆 | ❌ | ✅ list 保存历史 |
| 工具调用 | ❌ | ❌ |
| 状态管理 | ❌ | ✅ 手动消息列表 |
| 安全隔离 | ❌ | ❌ |
| 子代理 | ❌ | ❌ |
| 人机交互 | ❌ | ❌ |

---

## 阶段 2: 绑定工具（Function Calling）

### 核心思想
让 LLM 不仅能输出文本，还能输出结构化的"工具调用指令"。我们检测到工具调用后，执行工具，再把结果返回给 LLM。

### 解决的问题
- 阶段 1 中 LLM 只能"说话"，不能"做事"
- 需要让 LLM 主动决定何时调用工具、调用什么工具、传什么参数

### 完整代码

```python
"""阶段 2: 绑定工具（Function Calling）
用 llm.bind_tools() 让 LLM 可以调用工具，手动实现 ReAct 循环。
"""

import os
from dotenv import load_dotenv
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,  # 工具执行结果消息
)
from langchain_core.tools import tool  # 装饰器，把函数变成工具
from langchain_openai import AzureChatOpenAI
from pydantic import SecretStr

load_dotenv()

llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,
)

# ---------- 1. 定义工具 ----------
# @tool 装饰器会把函数的 docstring 和参数签名转换成 LLM 能理解的 JSON Schema
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。

    Args:
        city: 城市名称，例如 "北京"、"上海"
    """
    # 模拟真实的天气 API 调用
    weather_data = {
        "北京": "晴，25°C",
        "上海": "多云，28°C",
        "深圳": "雷阵雨，30°C",
    }
    return weather_data.get(city, f"未知城市: {city}")

# 把工具注册到 LLM，LLM 就知道这些工具可用
tools = [get_weather]
llm_with_tools = llm.bind_tools(tools)

# ---------- 2. 消息历史 ----------
messages = [
    SystemMessage(content="你是一个天气助手。如果用户问天气，请调用 get_weather 工具。"),
]

# ---------- 3. 手动 ReAct 循环 ----------
def run_agent(user_input: str) -> str:
    messages.append(HumanMessage(content=user_input))
    
    # 最多循环 3 轮，防止无限调用
    for turn in range(3):
        print(f"\n--- 第 {turn + 1} 轮 ---")
        
        # 调用 LLM（绑定了工具的版本）
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        
        # 检测 LLM 是否想要调用工具
        # tool_calls 是 LLM 返回的结构化工具调用列表
        if response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]
                
                print(f"工具调用: {tool_name}({tool_args})")
                
                # 找到对应的工具函数并执行
                tool_map = {t.name: t for t in tools}
                tool_func = tool_map[tool_name]
                result = tool_func.invoke(tool_args)
                
                print(f"工具结果: {result}")
                
                # 把工具执行结果用 ToolMessage 包装后加入历史
                # 注意：tool_id 必须和 LLM 返回的一致，用于匹配调用和结果
                messages.append(ToolMessage(content=result, tool_call_id=tool_id))
        else:
            # 没有工具调用，说明 LLM 已经有最终答案
            print("最终回答:", response.content)
            return response.content
    
    return "达到最大轮数限制"

# ---------- 4. 测试 ----------
run_agent("北京今天天气怎么样？")
```

### 关键代码解释

- `@tool` 装饰器：把普通 Python 函数转换成 LLM 可调用的工具，自动提取 docstring 和类型注解生成 JSON Schema
- `llm.bind_tools(tools)`：把工具的 Schema 绑定到 LLM，LLM 就知道这些工具的存在和使用方法
- `response.tool_calls`：LLM 返回的结构化工具调用列表，包含 `name`（工具名）、`args`（参数）、`id`（调用 ID）
- `ToolMessage`：工具执行结果的消息类型，必须携带 `tool_call_id` 与调用匹配
- **手动循环**：我们手动实现了"LLM → 工具 → LLM"的 ReAct 循环

### 局限性

| 问题 | 说明 |
|------|------|
| 手动循环 | 需要自己写 for 循环、检测 tool_calls、匹配 ToolMessage，容易出错 |
| 没有状态管理 | 消息列表还是手动管理，没有持久化、没有 checkpoint |
| 错误处理薄弱 | 工具执行出错怎么办？LLM 调用失败怎么办？都需要自己处理 |
| 没有并发支持 | 只能串行执行工具，无法并行调用多个工具 |
| 没有安全边界 | 工具直接在本地执行，危险操作（如 rm -rf）会直接影响系统 |

### 下一步要解决的问题
- 如何用框架来管理循环、状态、错误处理？
- 如何安全地执行危险操作？

### 演进对比表

| 维度 | 阶段 1（对话记忆） | 阶段 2（工具绑定） |
|------|-------------------|-------------------|
| LLM 调用 | ✅ 传入消息列表 | ✅ bind_tools 绑定工具 |
| 对话记忆 | ✅ list 保存历史 | ✅ list 保存历史 |
| 工具调用 | ❌ | ✅ 手动检测和执行 |
| 状态管理 | ✅ 手动消息列表 | ✅ 手动消息列表 |
| 安全隔离 | ❌ | ❌ |
| 子代理 | ❌ | ❌ |
| 人机交互 | ❌ | ❌ |

---

## 阶段 3: LangGraph 基础循环

### 核心思想
用 LangGraph 的 `StateGraph` 把 ReAct 循环建模成状态机。定义节点（agent、tools）和边（条件跳转），框架负责循环、状态管理、错误处理。

### 解决的问题
- 阶段 2 中需要手动写循环和状态管理
- 需要更健壮的错误处理、并发支持、持久化

### 完整代码

```python
"""阶段 3: LangGraph 基础循环
用 StateGraph 构建 ReAct 循环，框架负责状态管理和循环控制。
"""

import os
from dotenv import load_dotenv
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages  # 消息合并的 reducer
from langgraph.prebuilt import ToolNode  # 预构建的工具执行节点
from pydantic import SecretStr

load_dotenv()

# ---------- 1. 定义工具 ----------
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    weather_data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "雷阵雨，30°C"}
    return weather_data.get(city, f"未知城市: {city}")

@tool
def get_forecast(city: str, days: int = 3) -> str:
    """查询指定城市未来几天的天气预报。"""
    return f"{city} 未来 {days} 天的天气预报：每天都是好天气！"

tools = [get_weather, get_forecast]

# ---------- 2. 初始化 LLM ----------
llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,
)
llm_with_tools = llm.bind_tools(tools)

# ---------- 3. 定义状态（核心！）----------
# AgentState 是图中所有节点共享的状态
# Annotated[list[BaseMessage], add_messages] 表示：
#   - 状态类型是 list[BaseMessage]
#   - 用 add_messages 函数来合并状态更新（自动追加消息，而不是覆盖）
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ---------- 4. 定义节点 ----------
SYSTEM_PROMPT = "你是一个天气助手。需要时调用天气工具。"

async def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    """Agent 节点：调用 LLM，决定下一步做什么。"""
    # 把系统提示词加到消息列表前面
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    # 调用 LLM
    response = await llm_with_tools.ainvoke(messages)
    # 返回的 dict 会被合并到状态中（add_messages 会自动追加）
    return {"messages": [response]}

# 条件边：决定下一步是调用工具还是结束
def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """根据最后一条消息判断是否需要继续调用工具。"""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"  # 有工具调用，去 tools 节点
    return "end"        # 没有工具调用，结束

# ToolNode 是 LangGraph 预构建的节点，负责执行工具
# 它会自动处理 tool_calls 检测、并行执行、ToolMessage 包装
tool_node = ToolNode(tools)

# ---------- 5. 构建图 ----------
graph = StateGraph(AgentState)

# 添加节点
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# 添加边
graph.add_edge(START, "agent")  # 起点 → agent
# 条件边：agent → 要么 tools，要么 END
graph.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "end": END},
)
graph.add_edge("tools", "agent")  # 工具执行完 → 回到 agent

# ---------- 6. 编译图 ----------
# MemorySaver 是内存 checkpoint，支持中断和恢复
# 编译后得到的 APP 就是可以运行的 Agent
APP = graph.compile(checkpointer=MemorySaver())

# ---------- 7. 运行 ----------
async def run_agent():
    # config 中的 thread_id 用于区分不同会话
    config = {"configurable": {"thread_id": "weather-demo"}}
    
    # 流式输出，逐个 token 打印
    print("用户: 北京今天天气怎么样？未来3天呢？")
    print("AI: ", end="", flush=True)
    
    async for event in APP.astream(
        {"messages": [HumanMessage(content="北京今天天气怎么样？未来3天呢？")]},
        config=config,
        stream_mode="values",  # 每次返回完整状态
    ):
        last_msg = event["messages"][-1]
        if hasattr(last_msg, "content") and last_msg.content:
            # 只打印 AI 的文本内容，跳过工具调用
            if not getattr(last_msg, "tool_calls", None):
                print(last_msg.content, end="", flush=True)
    print()

# 运行
import asyncio
asyncio.run(run_agent())
```

### 关键代码解释

- **`AgentState`**：图的共享状态，使用 `Annotated` + `add_messages` 实现消息的自动追加（而不是覆盖）
- **节点（Node）**：图中的计算单元
  - `agent_node`：调用 LLM，决定下一步
  - `tool_node`：预构建的工具执行节点，自动处理并行调用
- **边（Edge）**：控制执行流
  - 普通边：`START → agent`、`tools → agent`
  - 条件边：`agent → should_continue → tools/END`
- **`graph.compile()`**：编译图得到可执行的应用，`MemorySaver` 提供 checkpoint 能力
- **`astream()`**：异步流式执行，支持 `stream_mode="values"` 每次返回完整状态
- **`thread_id`**：在 config 中指定，用于区分不同会话，支持多会话隔离

### 局限性

| 问题 | 说明 |
|------|------|
| 没有沙箱隔离 | 文件操作、Shell 命令直接在本地执行，有安全风险 |
| 没有会话持久化 | MemorySaver 只在内存中，程序重启后会话丢失 |
| 没有流式输出优化 | 虽然用了 astream，但没有区分 token 流和工具调用流 |
| 没有子代理 | 复杂任务都在主代理上下文，容易爆上下文 |
| 没有人机交互 | 工具执行前无法征求用户同意 |

### 下一步要解决的问题
- 如何安全地执行文件操作和 Shell 命令？
- 如何处理需要用户审批的操作？

### 演进对比表

| 维度 | 阶段 2（工具绑定） | 阶段 3（LangGraph 循环） |
|------|-------------------|-------------------------|
| LLM 调用 | ✅ bind_tools | ✅ bind_tools |
| 对话记忆 | ✅ list 保存历史 | ✅ State + add_messages |
| 工具调用 | ✅ 手动检测和执行 | ✅ ToolNode 自动执行 |
| 状态管理 | ✅ 手动消息列表 | ✅ StateGraph 自动管理 |
| 循环控制 | ✅ 手动 for 循环 | ✅ 条件边自动循环 |
| Checkpoint | ❌ | ✅ MemorySaver |
| 安全隔离 | ❌ | ❌ |
| 子代理 | ❌ | ❌ |
| 人机交互 | ❌ | ❌ |

---

## 阶段 4: 沙箱隔离 + 安全边界

### 核心思想
把文件操作、Shell 命令等危险操作放到远程沙箱（OpenSandbox）中执行，通过严格的路径校验和操作规则建立安全边界。沙箱采用懒初始化，只有真正需要时才创建。

### 解决的问题
- 阶段 3 中工具直接在本地执行，`rm -rf /` 会直接删除用户文件
- 需要安全隔离执行环境
- 需要对文件操作建立安全规则（如覆盖前先读）

### 完整代码

```python
"""阶段 4: 沙箱隔离 + 安全边界
把文件/Shell 操作放到远程 OpenSandbox 沙箱，增加路径校验和安全规则。
"""

import os
import shlex
from dotenv import load_dotenv
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from opensandbox import Sandbox
from opensandbox.config.connection import ConnectionConfig
from opensandbox.models import WriteEntry
from opensandbox.models.execd import RunCommandOpts
from datetime import timedelta
from pydantic import SecretStr

load_dotenv()

# ---------- 1. 配置 ----------
WORKSPACE_ROOT = "/home/user/workspace"  # 沙箱内的工作目录
SANDBOX_API_URL = os.getenv("OPENSANDBOX_API_URL", "http://127.0.0.1:38080")
SANDBOX_API_KEY = os.getenv("OPENSANDBOX_API_KEY", "sandbox-dev-api-key")
SANDBOX_IMAGE = "sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/code-interpreter:v1.1.0"

# ---------- 2. 沙箱懒初始化（核心！）----------
# 全局变量保存沙箱实例，只有第一次调用 get_sandbox() 时才创建
_sandbox: Sandbox | None = None
_read_paths: set[str] = set()  # 记录已读取的路径，用于覆盖前先读的校验

def build_connection_config() -> ConnectionConfig:
    """构建沙箱连接配置。"""
    from urllib.parse import urlparse
    parsed = urlparse(SANDBOX_API_URL)
    return ConnectionConfig(
        api_key=SANDBOX_API_KEY,
        domain=f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname,
        protocol=parsed.scheme,
        request_timeout=timedelta(seconds=300),
        use_server_proxy=True,
    )

async def get_sandbox() -> Sandbox:
    """懒初始化沙箱：第一次调用时创建，之后复用。"""
    global _sandbox
    if _sandbox is not None:
        return _sandbox
    
    print("正在创建沙箱...")
    _sandbox = await Sandbox.create(
        SANDBOX_IMAGE,
        entrypoint=["/opt/code-interpreter/code-interpreter.sh"],
        env={"PYTHON_VERSION": "3.11"},
        timeout=timedelta(minutes=10),
        ready_timeout=timedelta(seconds=300),
        connection_config=build_connection_config(),
    )
    # 确保工作目录存在
    await _sandbox.commands.run(f"mkdir -p {WORKSPACE_ROOT}")
    print(f"沙箱已就绪: {_sandbox.id}")
    return _sandbox

# ---------- 3. 路径安全校验（核心！）----------
def resolve_workspace_path(path: str) -> str:
    """解析并校验路径，防止路径穿越攻击。
    
    使用 os.path.commonpath 确保解析后的路径在允许的根目录下。
    这比简单的 startswith 更安全，因为它会处理 ../ 等相对路径。
    """
    # 解析绝对路径
    if path.startswith("/"):
        abs_path = path
    else:
        abs_path = f"{WORKSPACE_ROOT}/{path}"
    abs_path = os.path.normpath(abs_path)  # 规范化路径，处理 ../
    
    # 只允许在 WORKSPACE_ROOT 和 /tmp 下操作
    allowed_roots = (WORKSPACE_ROOT, "/tmp")
    # commonpath 返回两个路径的最长公共前缀
    # 如果公共前缀等于 root，说明 abs_path 在 root 目录下
    if not any(os.path.commonpath([root, abs_path]) == root for root in allowed_roots):
        raise ValueError(f"路径越界: {path}（仅允许 {WORKSPACE_ROOT} 和 /tmp 下）")
    return abs_path

# ---------- 4. 安全工具定义 ----------
@tool
async def read_file(path: str) -> str:
    """读取沙箱工作目录内的文本文件。"""
    abs_path = resolve_workspace_path(path)
    sandbox = await get_sandbox()
    
    # 先检查文件是否存在，避免沙箱 API 报错
    check = await sandbox.commands.run(f"test -f {shlex.quote(abs_path)}")
    if getattr(check, "exit_code", 1) != 0:
        return f"错误：文件不存在: {path}"
    
    content = await sandbox.files.read_file(abs_path)
    _read_paths.add(abs_path)  # 记录已读取的路径
    return f"文件 {abs_path} 内容:\n{content[:1000]}"  # 限制返回长度

@tool
async def write_file(path: str, content: str, overwrite: bool = False) -> str:
    """写入沙箱工作目录内的文本文件。
    
    安全规则：
    - 新文件可以直接创建
    - 覆盖已有文件前必须先读取同一路径（read_file -> write_file 同路径）
    """
    abs_path = resolve_workspace_path(path)
    sandbox = await get_sandbox()
    
    # 安全规则：覆盖前必须先读
    if abs_path not in _read_paths:
        # 检查文件是否已存在
        check = await sandbox.commands.run(f"test -e {shlex.quote(abs_path)}")
        if getattr(check, "exit_code", 1) == 0:
            return f"错误：覆盖已有文件前必须先读取同一路径: {path}\n请先调用 read_file('{path}')"
    
    await sandbox.files.write_files([WriteEntry(path=abs_path, data=content, mode=644)])
    _read_paths.add(abs_path)
    return f"已写入文件: {abs_path}（{len(content)} 字节）"

@tool
async def run_shell(command: str, timeout_sec: int = 30) -> str:
    """在沙箱工作目录中执行 shell 命令。"""
    sandbox = await get_sandbox()
    
    # 强制在工作目录下执行
    workspace_command = f"cd {shlex.quote(WORKSPACE_ROOT)} && {command}"
    execution = await sandbox.commands.run(
        workspace_command,
        opts=RunCommandOpts(timeout=timedelta(seconds=timeout_sec)),
    )
    
    stdout = execution.logs.stdout[0].text if execution.logs.stdout else ""
    stderr = execution.logs.stderr[0].text if execution.logs.stderr else ""
    exit_code = execution.exit_code if hasattr(execution, "exit_code") else 0
    
    output = (stdout + "\n" + stderr).strip()[:2000]
    return f"命令执行结果（exit_code={exit_code}）:\n{output}"

# ---------- 5. 构建 LangGraph ----------
tools = [read_file, write_file, run_shell]

llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,
)
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

SYSTEM_PROMPT = """你是一个代码助手，可以在沙箱中执行操作。
关键规则：
1. 所有文件操作都在沙箱的 /home/user/workspace 目录下
2. 覆盖已有文件前必须先读取同一路径
3. 执行危险命令前要向用户确认
"""

async def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "end"

tool_node = ToolNode(tools)

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")

APP = graph.compile(checkpointer=MemorySaver())

# ---------- 6. 运行 ----------
async def run_agent():
    config = {"configurable": {"thread_id": "sandbox-demo"}}
    
    print("用户: 在沙箱中创建一个 hello.py，内容是 print('Hello from sandbox!')，然后运行它")
    print("\n--- Agent 执行中 ---")
    
    async for event in APP.astream(
        {"messages": [HumanMessage(content="在沙箱中创建一个 hello.py，内容是 print('Hello from sandbox!')，然后运行它")]},
        config=config,
        stream_mode="values",
    ):
        last_msg = event["messages"][-1]
        msg_type = type(last_msg).__name__
        
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                print(f"\n[工具调用] {tc['name']}: {tc['args']}")
        elif msg_type == "ToolMessage":
            print(f"[工具结果] {last_msg.content[:200]}...")
        elif hasattr(last_msg, "content") and last_msg.content:
            if msg_type == "AIMessage":
                print(f"\n[AI] {last_msg.content}")

import asyncio
asyncio.run(run_agent())
```

### 关键代码解释

- **懒初始化**：`get_sandbox()` 使用全局变量 `_sandbox`，只有第一次调用时才创建沙箱实例。这样如果用户的问题不需要工具，就不会浪费资源创建沙箱。
- **路径校验**：`resolve_workspace_path()` 使用 `os.path.commonpath()` 而不是简单的 `startswith()`，因为：
  - `startswith()` 可以被绕过（例如 `/home/user/workspace/../../etc/passwd` 规范化后是 `/etc/passwd`，但 `startswith("/home/user/workspace")` 会返回 True）
  - `commonpath()` 计算两个路径的最长公共前缀，只有当公共前缀等于根目录时才允许操作
- **覆盖前先读**：`_read_paths` 集合记录已读取的路径，`write_file` 时检查目标路径是否已被读取过。这是一个重要的安全边界，防止 Agent 意外覆盖重要文件。
- **沙箱 API**：使用 OpenSandbox 的 `files.read_file`、`files.write_files`、`commands.run` 等 API 在远程沙箱中执行操作。

### 局限性

| 问题 | 说明 |
|------|------|
| 没有子代理 | 复杂任务都在主代理上下文，容易超出上下文窗口 |
| 没有人机交互 | 执行 Shell 命令等危险操作前无法征求用户同意 |
| 没有会话持久化 | MemorySaver 只在内存中 |
| 没有追踪 | 没有记录 Agent 的决策过程，难以调试和评估 |

### 下一步要解决的问题
- 如何把复杂任务拆分给子代理，节省主代理上下文？
- 如何在需要时暂停执行，等待用户输入？

### 演进对比表

| 维度 | 阶段 3（LangGraph 循环） | 阶段 4（沙箱隔离） |
|------|-------------------------|-------------------|
| LLM 调用 | ✅ bind_tools | ✅ bind_tools |
| 对话记忆 | ✅ State + add_messages | ✅ State + add_messages |
| 工具调用 | ✅ ToolNode 自动执行 | ✅ ToolNode + 沙箱执行 |
| 状态管理 | ✅ StateGraph | ✅ StateGraph |
| 循环控制 | ✅ 条件边 | ✅ 条件边 |
| Checkpoint | ✅ MemorySaver | ✅ MemorySaver |
| 安全隔离 | ❌ | ✅ OpenSandbox + 路径校验 |
| 安全规则 | ❌ | ✅ 覆盖前先读 |
| 懒初始化 | ❌ | ✅ 沙箱按需创建 |
| 子代理 | ❌ | ❌ |
| 人机交互 | ❌ | ❌ |

---

## 阶段 5: 子代理委派 + 人机交互

### 核心思想
引入子代理（Subagent）处理复杂子任务，实现上下文隔离；使用 LangGraph 的 `interrupt()` 实现人机交互，在需要时暂停执行等待用户输入。

### 解决的问题
- 阶段 4 中复杂任务会占用主代理大量上下文
- 危险操作（如 Shell 命令）需要用户审批
- 需要向用户澄清模糊的需求

### 完整代码

```python
"""阶段 5: 子代理委派 + 人机交互
子代理处理复杂任务（上下文隔离），interrupt() 实现人机交互（审批、澄清）。
"""

import os
from dotenv import load_dotenv
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import (
    BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage,
)
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt  # 中断，用于人机交互
from pydantic import SecretStr

load_dotenv()

# ---------- 1. 基础工具（模拟，不依赖真实沙箱）----------
@tool
def search_web(query: str) -> str:
    """搜索网络，返回相关结果的摘要。"""
    return f"搜索 '{query}' 的结果：\n1. LangGraph 官方文档: https://langchain-ai.github.io/langgraph/\n2. LangGraph 支持 interrupt 机制实现人机交互\n3. 子代理模式可以有效隔离上下文"

@tool
def fetch_web(url: str) -> str:
    """读取指定 URL 的完整正文。"""
    return f"网页 {url} 的内容：\nLangGraph 是一个用于构建有状态代理的框架。核心特性包括：\n- 状态管理\n- 循环控制\n- 中断与恢复（interrupt）\n- 持久化 checkpoint"

@tool
def ask_question(question: str, options: list[str] | None = None) -> str:
    """向用户提问并等待回答。
    
    当你需要用户的偏好、决策或额外信息时使用此工具。
    如果提供了 options，用户可以从中选择，也可以自由输入。
    """
    # interrupt() 会暂停图的执行，等待外部输入
    # 外部通过 invoke(resume_from_interrupt=True) 恢复执行
    answer = interrupt({
        "type": "ask_question",
        "question": question,
        "options": options or [],
    })
    return str(answer)

@tool
def run_shell(command: str) -> str:
    """执行 shell 命令。执行前需要用户审批。"""
    # 非 yolo 模式下，shell 命令需要用户审批
    approval = interrupt({
        "type": "shell_approval",
        "command": command,
    })
    if approval == "reject":
        return "用户拒绝执行该命令"
    if isinstance(approval, str) and approval not in ("approve", "yes"):
        command = approval  # 用户编辑后的命令
    
    # 模拟执行
    return f"命令 '{command}' 执行成功，输出：Hello World"

# ---------- 2. 子代理实现（核心！）----------
SUBAGENT_SYSTEM_PROMPT = """你是一个子代理，负责完成主代理委派给你的子任务。
关键要求：
- 专注完成指定的子任务，不要偏离主题
- 完成后给出简洁的总结，不要输出冗长的过程描述
- 你的总结会被返回给主代理，主代理只看到你的总结
"""

# 子代理使用的工具（排除 ask_question 和 delegate_to_subagent）
SUBAGENT_TOOLS = [search_web, fetch_web]

async def run_subagent(task: str, context: str = "") -> str:
    """在独立上下文中运行子代理，返回结果摘要。
    
    子代理有自己的消息历史，不会污染主代理的上下文。
    完成后只返回简洁总结给主代理。
    """
    # 子代理复用主代理的 LLM，但有独立的消息历史
    llm = AzureChatOpenAI(
        openai_api_type="azure",
        openai_api_version="2024-03-01-preview",
        deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
        azure_endpoint=os.getenv("OPENAI_BASE_URL"),
        streaming=True,
    )
    llm_with_tools = llm.bind_tools(SUBAGENT_TOOLS)
    tool_node = ToolNode(SUBAGENT_TOOLS)
    
    # 子代理独立的消息历史
    messages = [SystemMessage(content=SUBAGENT_SYSTEM_PROMPT)]
    if context:
        messages.append(HumanMessage(content=f"背景信息:\n{context}\n\n任务:\n{task}"))
    else:
        messages.append(HumanMessage(content=task))
    
    print(f"\n  [子代理启动] 任务: {task[:50]}...")
    
    # 子代理内部循环，最多 5 轮
    for turn in range(5):
        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)
        
        if not getattr(response, "tool_calls", None):
            # 没有工具调用，子代理完成
            summary = response.content or ""
            print(f"  [子代理完成] 总结: {summary[:80]}...")
            return summary
        
        # 执行工具
        for tc in response.tool_calls:
            print(f"  [子代理工具调用] {tc['name']}: {tc['args']}")
        
        tool_results = await tool_node.ainvoke({"messages": messages})
        for msg in tool_results.get("messages", []):
            messages.append(msg)
            if isinstance(msg, ToolMessage):
                print(f"  [子代理工具结果] {msg.content[:60]}...")
    
    return "子代理达到最大轮数限制"

# ---------- 3. 子代理工具（主代理可用）----------
@tool
async def delegate_to_subagent(task: str, context: str = "") -> str:
    """将复杂子任务委派给子代理执行。
    
    子代理拥有独立的上下文，不会占用主代理的上下文窗口。
    适用于：
    - 需要搜索和阅读多个网页的调研任务
    - 需要多步工具调用的复杂操作
    - 主代理希望保持上下文精简时
    
    子代理完成后会返回简洁的总结。
    """
    return await run_subagent(task, context)

# ---------- 4. 主代理构建 ----------
MAIN_TOOLS = [search_web, fetch_web, ask_question, run_shell, delegate_to_subagent]

llm = AzureChatOpenAI(
    openai_api_type="azure",
    openai_api_version="2024-03-01-preview",
    deployment_name=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    openai_api_key=SecretStr(os.getenv("OPENAI_API_KEY", "")),
    azure_endpoint=os.getenv("OPENAI_BASE_URL"),
    streaming=True,
)
llm_with_tools = llm.bind_tools(MAIN_TOOLS)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

MAIN_SYSTEM_PROMPT = """你是一个全能助手，可以使用多种工具完成任务。
关键规则：
1. 复杂的调研任务请委派给子代理（delegate_to_subagent）
2. 执行 shell 命令前会自动请求用户审批
3. 需求不明确时使用 ask_question 向用户澄清
4. 子代理完成后你会收到总结，基于总结继续处理
"""

async def agent_node(state: AgentState) -> dict[str, list[BaseMessage]]:
    messages = [SystemMessage(content=MAIN_SYSTEM_PROMPT)] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "end"

tool_node = ToolNode(MAIN_TOOLS)

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")

# interrupt_before=["tools"] 表示在执行 tools 节点前检查是否需要中断
# 这样当工具调用需要 interrupt() 时，框架会正确处理
APP = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["tools"],  # 关键：在工具执行前检查中断
)

# ---------- 5. 运行（演示 interrupt 处理）----------
async def run_with_interrupt_handling():
    """运行 Agent，处理 interrupt（人机交互）。
    
    当图执行到 interrupt() 时会暂停，返回 None。
    我们需要检测中断，获取用户输入，然后恢复执行。
    """
    config = {"configurable": {"thread_id": "subagent-demo"}}
    
    user_input = "帮我调研一下 LangGraph 的 interrupt 机制，然后创建一个演示脚本"
    print(f"用户: {user_input}")
    print("\n=== 开始执行 ===")
    
    # 第一次调用，可能会中断
    result = await APP.ainvoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
    )
    
    # 检查是否有中断
    state = await APP.aget_state(config)
    while state.next and "tools" in state.next:
        # 有中断需要处理
        interrupt_value = state.tasks[0].interrupts[0].value if state.tasks and state.tasks[0].interrupts else None
        
        if interrupt_value:
            interrupt_type = interrupt_value.get("type")
            
            if interrupt_type == "shell_approval":
                # Shell 命令审批
                command = interrupt_value["command"]
                print(f"\n[需要审批] 执行命令: {command}")
                user_approval = input("输入 approve 执行，reject 拒绝，或输入修改后的命令: ")
                
                # 恢复执行，传入用户的审批结果
                result = await APP.ainvoke(
                    None,  # None 表示继续之前的执行
                    config=config,
                    input={"user_input": user_approval},
                )
            
            elif interrupt_type == "ask_question":
                # 向用户提问
                question = interrupt_value["question"]
                options = interrupt_value.get("options", [])
                print(f"\n[需要输入] {question}")
                if options:
                    print(f"选项: {options}")
                user_answer = input("你的回答: ")
                
                result = await APP.ainvoke(
                    None,
                    config=config,
                    input={"user_input": user_answer},
                )
        
        # 更新状态，继续检查
        state = await APP.aget_state(config)
    
    # 执行完成，打印最终结果
    final_msg = result["messages"][-1]
    print(f"\n=== 最终回答 ===\n{final_msg.content}")

# 注意：由于需要交互式输入，此代码需要在真实终端中运行
# 这里只展示架构，不实际执行
# import asyncio
# asyncio.run(run_with_interrupt_handling())

print("""
架构说明：
1. 主代理收到任务后，决定委派给子代理调研 LangGraph interrupt 机制
2. 子代理独立运行，调用 search_web 和 fetch_web，完成后返回总结
3. 主代理收到总结后，决定创建演示脚本
4. 创建脚本需要 run_shell，触发 interrupt 请求用户审批
5. 用户批准后，继续执行完成任务
""")
```

### 关键代码解释

- **子代理模式**：
  - `run_subagent()` 创建独立的消息历史，与主代理完全隔离
  - 子代理完成后只返回简洁总结，主代理上下文不会被子代理的工具调用细节污染
  - 子代理使用的工具是主代理工具的子集（排除 `ask_question` 和 `delegate_to_subagent`，避免递归和混淆）

- **`interrupt()` 机制**：
  - `interrupt(value)` 会暂停图的执行，把 `value` 暴露给外部
  - 外部通过 `APP.aget_state(config)` 检查 `state.next` 和 `state.tasks[0].interrupts` 来检测中断
  - 恢复执行时调用 `APP.ainvoke(None, config=config, input={...})`，传入用户输入
  - `graph.compile(interrupt_before=["tools"])` 确保在工具执行前检查中断点

- **人机交互的两种场景**：
  - `ask_question`：需求不明确时向用户澄清
  - `run_shell` 审批：危险操作前征求用户同意

### 演进对比表

| 维度 | 阶段 4（沙箱隔离） | 阶段 5（子代理 + 人机交互） |
|------|-------------------|---------------------------|
| LLM 调用 | ✅ bind_tools | ✅ bind_tools |
| 对话记忆 | ✅ State + add_messages | ✅ State + add_messages |
| 工具调用 | ✅ ToolNode + 沙箱 | ✅ ToolNode + 沙箱 |
| 状态管理 | ✅ StateGraph | ✅ StateGraph |
| 循环控制 | ✅ 条件边 | ✅ 条件边 |
| Checkpoint | ✅ MemorySaver | ✅ MemorySaver |
| 安全隔离 | ✅ OpenSandbox | ✅ OpenSandbox |
| 安全规则 | ✅ 覆盖前先读 | ✅ 覆盖前先读 |
| 懒初始化 | ✅ | ✅ |
| 子代理 | ❌ | ✅ 独立上下文 |
| 人机交互 | ❌ | ✅ interrupt() |
| 任务拆分 | ❌ | ✅ delegate_to_subagent |

---

## 各模式适用场景对比表

| 阶段 | 名称 | 适用场景 | 优点 | 缺点 |
|------|------|----------|------|------|
| 0 | 纯 LLM 调用 | 一次性问答、简单翻译、文本生成 | 最简单、最快、无依赖 | 无记忆、无工具、无状态 |
| 1 | 对话记忆 | 多轮对话、聊天机器人、客服 | 支持上下文连贯对话 | 上下文会爆炸、不能用工具 |
| 2 | 工具绑定 | 需要调用外部 API 的简单应用 | LLM 可以主动调用工具 | 手动循环、错误处理薄弱、无安全边界 |
| 3 | LangGraph 循环 | 大多数 Agent 应用、工具调用型助手 | 框架管理循环和状态、支持 checkpoint、并发工具调用 | 无安全隔离、无持久化 |
| 4 | 沙箱隔离 | 需要执行代码、读写文件、运行命令的 Agent | 安全隔离执行环境、路径校验、安全规则 | 无持久化、无追踪、上下文易爆 |
| 5 | 子代理 + 人机交互 | 复杂任务处理、需要用户审批的场景 | 上下文隔离、任务拆分、人机协作 | 架构更复杂、需要处理中断恢复 |

---

## 总结

本教程展示了 Agent 架构的完整演进路径：

1. **阶段 0**：从最简单的 `llm.invoke()` 开始，理解 LLM 的基本调用模式
2. **阶段 1**：增加消息列表实现多轮对话，理解上下文的本质
3. **阶段 2**：绑定工具让 LLM 可以调用外部功能，理解 Function Calling 的工作原理
4. **阶段 3**：用 LangGraph 管理循环和状态，让框架处理复杂的控制流
5. **阶段 4**：引入沙箱隔离和安全规则，确保 Agent 操作不会危害本地系统
6. **阶段 5**：增加子代理和人机交互，支持复杂任务拆分和用户参与决策

每个阶段都解决了前一阶段的核心问题，同时引入了新的能力。最终的架构（阶段 5）就是 `agent_demo` 项目的核心设计。

> **下一步学习**：可以阅读 `agent_demo/` 下的源码，了解项目如何在这个基础上增加：
> - 会话持久化（JSON 文件存储）
> - 流式输出优化（区分 token 流和工具调用流）
> - JSONL 追踪（用于调试和评估）
> - CLI 交互（prompt-toolkit 支持中文和方向键）
> - 更多工具（Tavily 搜索、网页抓取）
