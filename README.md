# 云端沙箱 Agent

基于 **OpenSandbox + LangGraph** 的工具调用 Agent。文件读写和 Shell 执行均在 Kubernetes 沙箱中运行，不影响本地文件系统；联网搜索通过 Tavily 在本地调用。

## 架构

```
用户输入 → TUI(prompt-toolkit) → 本地 Agent(LangGraph + LLM)
                                      ↓
                         ┌────────────┴────────────┐
                         ↓                         ↓
                Tavily 搜索/页面抽取        OpenSandbox SDK
                                                   ↓
                                             k3d/K8s 沙箱执行
```

- **Agent 主体**：本地运行，负责 LLM 推理和 LangGraph 状态管理
- **Web 工具**：`search_web` 用来发现候选 URL，`fetch_web` 用来按需抽取页面正文
- **沙箱工具**：文件读写和 Shell 执行通过 OpenSandbox SDK 远程调用
- **会话历史**：对话消息持久化到本地 JSON，可列出历史会话并继续对话
- **沙箱隔离**：每次进入会话创建独立沙箱，退出时自动销毁
- **终端交互**：使用 `prompt-toolkit` 支持中文输入、方向键编辑、输入历史和命令补全

## 模块结构

| 路径 | 说明 |
|------|------|
| `agent.py` | 入口脚本，只负责启动异步 main |
| `agent_demo/config.py` | 环境变量和默认参数 |
| `agent_demo/tools.py` | LangChain tools，包括 web、文件和 Shell 工具 |
| `agent_demo/graph.py` | LangGraph 节点和边 |
| `agent_demo/runner.py` | CLI 参数、会话循环和流式输出 |
| `agent_demo/ui.py` | 终端输入、命令帮助、工具调用展示 |
| `agent_demo/conversations.py` | 会话 JSON 持久化 |
| `agent_demo/sandbox.py` | OpenSandbox 懒初始化和清理 |

## 工具列表

| 工具 | 说明 | 后端 |
|------|------|---------|
| `search_web` | 搜索网络，返回较多候选结果；每条结果单独截断摘要 | Tavily Search |
| `fetch_web` | 按 URL 抽取完整页面正文，适合在搜索后精读 | Tavily Extract |
| `read_file` | 读取沙箱内文本文件 | `sandbox.files.read_file()` |
| `write_file` | 写入沙箱内文本文件；新文件可直接创建，覆盖已有文件前必须先读 | `sandbox.files.write_files()` |
| `run_shell` | 在沙箱工作目录执行 Shell 命令 | `sandbox.commands.run()` |

### Web 搜索流程

`search_web` 不再把整体结果粗暴截断，而是默认取更多候选结果，并对每条结果的 `content` 单独截断。这样模型能看到更多 URL 和摘要。

当模型需要完整页面内容时，会继续调用 `fetch_web(url)`。`fetch_web` 使用 Tavily Extract API 以 Markdown 形式抽取正文，并通过 `max_chars` 控制上下文大小。这个设计比默认在搜索里带上全部 raw content 更适合 demo：搜索负责发现，fetch 负责精读。

## 快速开始

### 1. 前置条件

- Docker Desktop（运行中）
- k3d、kubectl、helm
- Python 3.10+、uv

### 2. 创建 k3d 集群并部署 OpenSandbox

```bash
# 创建 k3d 集群（把 NodePort 30080 直接映射到宿主机 38080）
k3d cluster create sandbox --agents 1 -p '38080:30080@server:0'
# 已有集群追加映射：k3d cluster edit sandbox --port-add 38080:30080@server:0

# 克隆 OpenSandbox 并部署
git clone --depth 1 https://github.com/alibaba/OpenSandbox.git /tmp/OpenSandbox
cd /tmp/OpenSandbox/kubernetes/charts
helm dependency build opensandbox
helm install opensandbox ./opensandbox \
  --namespace opensandbox-system \
  --create-namespace \
  --set opensandbox-server.server.env[0].name=OPENSANDBOX_INSECURE_SERVER \
  --set opensandbox-server.server.env[0].value=YES \
  --set opensandbox-server.configToml="[server]\nhost = \"0.0.0.0\"\nport = 80\napi_key = \"sandbox-dev-api-key\"\n\n[log]\nlevel = \"INFO\"\n\n[runtime]\ntype = \"kubernetes\"\nexecd_image = \"sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/execd:v1.0.19\"\n\n[kubernetes]\nkubeconfig_path = \"\"\nnamespace = \"opensandbox\"\ninformer_enabled = true\nworkload_provider = \"batchsandbox\"\nbatchsandbox_template_file = \"/etc/opensandbox/example.batchsandbox-template.yaml\"\n\n[egress]\nimage = \"sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/egress:v1.1.1\"\nmode = \"dns+nft\"" \
  --set opensandbox-server.server.replicaCount=1

# 修复 controller（移除不兼容参数）
kubectl patch deploy -n opensandbox-system opensandbox-controller-manager --type=json \
  -p='[{"op":"replace","path":"/spec/template/spec/containers/0/args","value":["--leader-elect","--health-probe-bind-address=:8081","--zap-log-level=info","--kube-client-qps=100","--kube-client-burst=200","--image-committer-image=sandbox-registry.cn-zhangjiakou.cr.aliyuncs.com/opensandbox/image-committer:v0.1.0","--commit-job-timeout=10m"]}]'

# 创建工作命名空间
kubectl create namespace opensandbox
```

### 3. 安装依赖并配置

```bash
# 安装依赖
uv sync

# 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 4. 运行

```bash
uv run python agent.py
```

默认会新建一个会话。进入交互后可以连续提问，使用 `/exit` 或 `/quit` 保存并退出。

回答会以流式方式输出；工具调用统一显示为：

```text
Tool - search_web - {"query": "..."}
Tool result - search_web - Success - Output tokens 420 - Output Prefix results=8; first=...
```

这里不再打印 ReAct 的 Thought/Action/Observation 阶段。工具结果仍会进入 LangGraph 消息历史，模型可以继续基于结果推理；删掉的只是额外的观察阶段日志。

### 5. 会话管理

```bash
# 新建会话（默认行为）
uv run python agent.py new

# 列出历史会话
uv run python agent.py list

# 继续历史会话
uv run python agent.py resume <conversation_id>

# 查看历史会话内容
uv run python agent.py show <conversation_id>
```

交互内置命令：

| 命令 | 说明 |
|------|------|
| `/history` | 显示当前会话最近消息 |
| `/sessions` | 列出历史会话 |
| `/resume <conversation_id>` | 切换到指定历史会话 |
| `/new` | 开始一个新会话 |
| `/help` | 显示交互命令 |
| `/exit` / `/quit` | 保存并退出 |

会话历史保存在 `.agent_conversations/`。继续旧会话会恢复对话消息历史。沙箱按需创建：只有调用 `read_file`、`write_file`、`run_shell` 这些沙箱工具时才会连接 OpenSandbox；如果一轮对话只搜索网页或直接回答，就不会创建沙箱。沙箱文件系统是新建的，不会自动恢复上次沙箱里的文件。

## 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OPENAI_API_KEY` | LLM API Key | - |
| `OPENAI_BASE_URL` | LLM API 地址 | - |
| `OPENAI_MODEL` | 模型名称 | gpt-4o-mini |
| `TAVILY_API_KEY` | 搜索 API Key | - |
| `OPENSANDBOX_API_URL` | OpenSandbox 服务地址 | http://127.0.0.1:38080 |
| `OPENSANDBOX_API_KEY` | OpenSandbox API Key | sandbox-dev-api-key |
| `OPENSANDBOX_IMAGE` | 沙箱镜像 | opensandbox/code-interpreter:v1.1.0 |
| `OPENSANDBOX_TIMEOUT_MIN` | 沙箱超时（分钟） | 10 |
| `AGENT_CONVERSATION_DIR` | 会话历史目录 | .agent_conversations |
| `AGENT_INPUT_HISTORY` | 终端输入历史文件 | .agent_input_history |

## 清理

```bash
# 删除 k3d 集群
k3d cluster delete sandbox
```

## 参考文献

- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [OpenSandbox](https://github.com/alibaba/OpenSandbox) — 阿里云开源 AI 沙箱平台
- [LangGraph](https://github.com/langchain-ai/langgraph) — LLM 状态图框架
- [Tavily Python SDK](https://docs.tavily.com/sdk/python/reference) — Search / Extract API
