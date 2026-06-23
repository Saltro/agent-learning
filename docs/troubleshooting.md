## 工具结果被当成“助手”正文输出

### 现象

工具调用结束后，终端会出现类似下面的输出：

```text
助手: {"ok": false, "error": "...", "hint": "..."}
Tool - write_file - result: ok=False, error=...
```

用户能看到完整工具 JSON，既重复，又把原本只应该给模型看的结构化消息暴露到了聊天区。

### 根因

`APP.astream(..., stream_mode=["messages", "values"])` 的 `messages` 流不只包含模型生成的 `AIMessageChunk`，也会包含 `ToolMessage`。

之前的 TUI 只检查 `chunk.content` 是否是字符串，导致 `ToolMessage.content` 里的 JSON 被当成模型 token 直接打印成 `助手:`。

### 处理

在 `agent_demo/runner.py` 的 `messages` 分支中跳过 `ToolMessage`。工具结果只在 `values` 分支通过 `print_tool_result()` 展示摘要。

当前展示格式：

```text
Tool result - run_shell - Success - Output tokens 42 - Output Prefix ...
```

### 后续注意

如果后续继续扩展 LangGraph streaming，不要默认把所有 `messages` stream 内容都打印给用户。至少要区分：

- `AIMessageChunk`: 可作为模型回复流式输出
- `ToolMessage`: 给模型看的工具返回，默认只展示摘要
- 非文本 chunk: 不应直接打印

## 新文件创建被 read-before-write 规则卡住

### 现象

让 Agent 创建一个新文件时，它可能先调用：

```text
read_file("random_number.py")
```

读取失败后再调用：

```text
write_file("random_number.py", ...)
```

但旧逻辑要求任何写入都必须先成功读取同一路径，于是出现：

```text
read_file: 文件不存在
write_file: 写入前必须先读取同一路径
```

这会让新建文件任务陷入自相矛盾。

### 根因

“写前必须读”的规则最初是为了避免覆盖已有文件，但实现成了所有写入都必须先成功 `read_file`。这对新文件不成立：新文件本来就读不到。

另一个问题是 OpenSandbox files API 在读取不存在文件时会触发底层 HTTP 404，并可能把 SDK traceback 打到终端，影响 demo 体验。

### 处理

`agent_demo/tools.py` 调整为：

- `read_file` 先用 `test -f <path>` 判断文件是否存在，避免直接触发 files API 的 404 traceback。
- 如果文件不存在，记录到 `_known_missing_paths`，并返回结构化错误，提示可以直接创建新文件。
- `write_file` 对不存在的新文件允许直接创建。
- 如果目标文件已经存在且此前没有 `read_file`，仍拒绝覆盖，并提示先读取。

这样保留了覆盖保护，也支持最常见的新建文件工作流。

### 验证建议

用交互命令验证：

```text
那你简单写一个随机数生成器的python脚本，然后执行10次我看看
```

预期行为：

- `write_file` 可以创建 `random_number.py`
- `run_shell` 可以执行脚本
- 用户界面只显示工具调用和工具结果摘要，不显示底层 traceback

## 相对路径命令第一次执行失败

### 现象

创建 `random_generator.py` 后，Agent 调用：

```text
run_shell("for i in {1..10}; do python3 random_generator.py; done")
```

第一次返回非 0，随后改成绝对路径 `/home/user/workspace/random_generator.py` 才成功。

### 根因

`write_file` 写入的是沙箱工作目录 `/home/user/workspace`，但 `run_shell` 旧实现没有显式 `cd` 到这个目录。相对路径命令依赖沙箱进程默认目录，容易失败。

另一个体验问题是工具 JSON 里的 `ok=true` 只表示 SDK 调用成功，不代表 shell 命令成功。旧 UI 对 `exit_code=2` 仍显示 `Success`，容易误导。

### 处理

- `run_shell` 执行前自动拼接 `cd /home/user/workspace && <command>`。
- 工具返回保留用户原始 `command`，并增加 `workdir` 字段。
- `run_shell` 的 `ok` 改为 `exit_code == 0`，让模型和 UI 都把非零退出码视为失败。
- `Tool result` 摘要在存在 `exit_code` 时以 `exit_code == 0` 判断 Success/Failed。

## interrupt() 在 ToolNode 内使用需要 checkpointer

### 现象

在 ToolNode 内调用 `interrupt()` 时抛出异常，agent 无法正常暂停等待外部输入。

### 根因

如果 graph 编译时没有 `checkpointer=MemorySaver()`，调用 `interrupt()` 会抛出异常。`interrupt()` 依赖 checkpointer 来保存和恢复 graph 状态。

### 处理

确保编译 graph 时传入 checkpointer：

```python
from langgraph.checkpoint.memory import MemorySaver

graph.compile(checkpointer=MemorySaver())
```

## 子代理达到最大轮数限制

### 现象

子代理执行复杂任务时提前终止，最终答案不完整。

### 根因

子代理默认最多执行 `SUBAGENT_MAX_TURNS`（5）轮工具调用。如果任务复杂度超过此限制，子代理会在达到上限后停止。

### 处理

如果任务复杂度超过默认限制，可以在 `config.py` 中调大 `SUBAGENT_MAX_TURNS` 的值。

## yolo 模式跳过审批

### 现象

每次执行 shell 命令都需要人工确认，影响自动化评测和演示效率。

### 根因

默认情况下，`run_shell` 工具在执行前会请求人工审批，防止误操作。

### 处理

启动时加 `--yolo` 参数可以跳过所有 shell 命令的人工审批。eval runner 默认在 yolo 模式下运行（通过 `yolo_mode_var.set(True)` 设置）。
