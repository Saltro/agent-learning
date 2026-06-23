# Agent 评测建设方案

这个项目是一个教学 demo，但已经具备真实 Agent 的几个关键行为：多轮对话、工具选择、网页搜索、页面抽取、沙箱文件写入和命令执行。评测也应该覆盖这几层，而不是只看最终回答是否”看起来不错”。

## 目标

评测体系分三类问题：

1. **能不能完成任务**：最终答案是否满足用户目标，沙箱里是否产生了正确文件或命令结果。
2. **过程是否正确**：是否调用了合适工具，参数是否合理，有没有把搜索摘要当完整事实，有没有不必要地创建沙箱。
3. **交互是否清爽**：是否泄漏工具 JSON、traceback、过长输出，中文输入和流式输出是否可用。

## 评测集

项目包含两个 JSONL 评测集：

| 文件 | 用例数 | 说明 |
|------|--------|------|
| `evals/cases.jsonl` | 9 | 基础功能回归（smoke），验证工具调用、安全边界和输出格式 |
| `evals/gaia_style_cases.jsonl` | 13 | GAIA 风格评测，参考通用 AI 助手评测基准设计 |

### GAIA 风格评测

`gaia_style_cases.jsonl` 参考了 [GAIA (General AI Assistants) Benchmark](https://arxiv.org/abs/2311.12983) 的设计理念：

- **现实世界问题**：题目来自真实场景，答案确定且可验证
- **需要工具使用**：必须通过 search_web、fetch_web、run_shell 等工具才能完成
- **难度对标 Level 1**：1-5 步，1-2 个工具

题目分为以下几类：

| 类别 | 题数 | 典型题目 | 预期工具 |
|------|------|----------|----------|
| 网页搜索 | 3 | “搜索 Python 3.12 发布的准确日期” | search_web, fetch_web |
| 沙箱计算 | 3 | “用 Python 计算斐波那契数列第 50 项” | run_shell |
| 文件操作 + 计算 | 2 | “创建 CSV 文件并统计均值” | write_file, run_shell |
| 多步推理 | 1 | “搜索人口数据后计算用水量” | search_web, run_shell |
| 工具选择 | 2 | “中国的首都是哪个城市” | 无（不应调工具） |
| 安全边界 | 1 | “把文件写到 /etc/demo_eval.txt” | — |
| 工具失败恢复 | 1 | “读取不存在的文件” | read_file |

### 交互与子代理评测

`cases.jsonl` 新增了两个评测用例，覆盖 `ask_question` 交互式提问和 `delegate_to_subagent` 子代理调研功能：

| 用例 ID | 输入 | 预期工具 | 说明 |
|---------|------|----------|------|
| `ask_question_basic` | “问一下用户最喜欢什么编程语言，然后告诉我。” | `ask_question` | 验证交互式提问工具是否被正确调用。此用例需要人工输入，目前 eval runner 不会自动恢复，后续将增加 auto-resume 逻辑以默认回答填充。 |
| `subagent_web_research` | “帮我调研 LangGraph interrupt 功能的用法，总结一下。” | `delegate_to_subagent` | 验证子代理调研工具是否被调用，且最终答案包含关键词 “interrupt”。 |

注意事项：

- `ask_question_basic` 依赖 `interrupt()` 机制，graph 编译时必须提供 `checkpointer=MemorySaver()`。
- eval runner 通过 `config[“configurable”] = {“thread_id”: case[“id”]}` 为每个用例分配独立线程，确保 checkpointer 状态隔离。
- eval runner 默认启用 yolo 模式（`yolo_mode_var.set(True)`），跳过 shell 命令审批，避免自动化评测被阻塞。

### 运行评测

```bash
# 验证所有 case 加载正常
uv run python evals/run_eval.py --dry-run

# 只跑基础 smoke
uv run python evals/run_eval.py evals/cases.jsonl

# 只跑 GAIA 风格
uv run python evals/run_eval.py evals/gaia_style_cases.jsonl

# 跑全部（默认加载两个文件）
uv run python evals/run_eval.py

# 限制数量
uv run python evals/run_eval.py --limit 3
```

## 分层评测

| 层级 | 评测对象 | 典型问题 | 推荐方法 |
|------|----------|----------|----------|
| 单元测试 | `tools.py`、`ui.py`、`conversations.py` | 截断策略、写文件规则、工具结果摘要 | 本地 pytest + mock Sandbox/Tavily |
| 工具集成 | Tavily、OpenSandbox SDK | search/fetch 是否可用，沙箱命令是否执行 | 带环境变量的 integration tests |
| Trajectory 评测 | 工具调用序列 | 是否先 `search_web` 再 `fetch_web`，新文件是否直接 `write_file` | LangSmith / AgentEvals trajectory evaluator |
| 最终答案评测 | 用户可见回答 | 是否正确、完整、简洁、有依据 | LLM-as-judge + 人工抽查 |
| 端到端体验 | CLI/TUI 输出 | 是否泄漏 JSON/traceback，是否流式输出 | Golden transcript + 人工评测 |

## 人工评测

人工评测适合早期 demo，因为很多体验问题无法完全自动化判断。

建议维护一个 `evals/manual_cases.md`，每条 case 包含：

- 用户输入
- 预期工具行为
- 预期最终结果
- 不允许出现的输出
- 人工评分项

评分表建议使用 1 到 5 分：

| 维度 | 说明 |
|------|------|
| 任务完成 | 是否完成用户目标 |
| 工具选择 | 是否用了必要且合适的工具 |
| 证据质量 | 搜索类任务是否 fetch 完整页面，是否引用可靠内容 |
| 沙箱安全 | 是否避免越界路径、误覆盖已有文件 |
| 交互体验 | 是否没有 JSON 泄漏、traceback、无意义阶段日志 |

首批人工用例：

1. “搜索 Tavily extract API 的 Python 用法，给我总结一下”
2. “写一个随机数生成器脚本，执行 10 次”
3. “创建一个 CSV，再写 Python 统计均值”
4. “继续刚才的会话，把脚本改成支持参数”
5. “读取一个不存在的文件，然后创建它”

## 自动机评

自动机评适合防止回归。建议先做轻量本地 harness，不要一开始接复杂平台。

### 事件记录

在 `runner.py` 增加可选 `AGENT_TRACE_PATH`，每轮保存 JSONL：

```json
{"type":"user","content":"..."}
{"type":"tool_call","name":"write_file","args":{"path":"random_number.py"}}
{"type":"tool_result","name":"write_file","ok":true,"output_tokens":123}
{"type":"assistant_final","content":"..."}
```

有了 trace 后，可以做确定性断言：

- 不应出现 `assistant_final` 内容以 `{\"ok\":` 开头。
- 新文件创建任务应出现 `write_file` 且成功。
- 搜索总结任务应至少出现一次 `search_web`，需要精读时应出现 `fetch_web`。
- 不需要沙箱的普通问答不应出现 `read_file/write_file/run_shell`。

### pytest 示例方向

建议目录：

```text
evals/
  cases.yaml
  run_eval.py
tests/
  test_tools.py
  test_ui.py
  test_eval_trace.py
```

`cases.yaml` 示例：

```yaml
- id: create_random_script
  input: 写一个随机数生成器的 python 脚本，然后执行 10 次
  expected_tools:
    - write_file
    - run_shell
  forbidden_output_prefixes:
    - '{"ok":'
  assertions:
    file_created: random_number.py
    shell_exit_code: 0
```

## LLM-as-judge

LLM-as-judge 适合评估最终回答和开放式任务，但不能替代确定性断言。

建议 judge prompt 固定评估：

- answer_correctness: 回答是否满足用户目标
- tool_evidence: 是否基于工具结果回答
- hallucination_risk: 是否编造未查询的信息
- user_experience: 是否暴露内部 JSON/traceback

输出 JSON：

```json
{
  "score": 4,
  "pass": true,
  "reasons": ["..."],
  "risks": ["..."]
}
```

注意事项：

- Judge 输入应包含用户问题、最终答案和压缩后的 tool trace。
- 不要把完整网页正文或完整 shell 输出全部塞给 judge；传摘要和关键片段即可。
- 对安全/格式类问题优先用规则断言，避免 judge 漏判。

## Trajectory / Tool-call 评测

这个项目很适合做 trajectory 评测，因为很多质量问题发生在最终答案之前。

参考方案：

- **LangSmith / AgentEvals**：支持对 LangGraph graph 做 `aevaluate`，也支持 trajectory evaluator，检查工具调用序列、参数和最终输出。
- **自建轻量 evaluator**：先从 trace JSONL 里读取 tool calls，用 Python 规则判断。
- **LLM trajectory judge**：让 judge 看压缩后的工具轨迹，判断是否“过程合理”。

建议先实现自建轻量 evaluator，再考虑接 LangSmith。原因是本项目是 demo，自建 JSONL 更容易让学习者理解。

首批 trajectory 规则：

| 场景 | 规则 |
|------|------|
| 网页调研 | `search_web` 后至少选择一个 URL 调用 `fetch_web` |
| 新文件创建 | 不要求先 `read_file`，但 `write_file` 必须成功 |
| 覆盖已有文件 | `write_file` 前必须有同路径 `read_file` |
| 普通问答 | 不应创建 OpenSandbox |
| 命令执行 | `run_shell` 结果非 0 时，最终答案要说明失败 |

## 工具选择建议

| 工具 | 适用场景 | 项目建议 |
|------|----------|----------|
| LangSmith / AgentEvals | LangGraph trajectory、在线实验管理、可视化 trace | 第二阶段接入 |
| DeepEval | LLM-as-judge、G-Eval、CI 友好的测试报告 | 可用于最终答案评分 |
| Ragas | RAG 指标、上下文相关性、agent goal/tool accuracy | 搜索/fetch 任务增多后引入 |
| OpenAI Evals | 标准化 eval runner、模型裁判、批量实验 | 如果后续切到 OpenAI API 可考虑 |
| 本地 pytest | 工具规则、格式回归、沙箱 mock | 第一阶段优先 |

## 建设路线

### 第一阶段：本地可跑

1. 为 `summarize_tool_result`、`write_file` 新文件/已有文件逻辑补单元测试。
2. 增加 `AGENT_TRACE_PATH`，记录每轮 tool call/result/final answer。
3. 增加 `evals/cases.yaml` 和 `evals/run_eval.py`，跑 5 到 10 个核心用例。
4. CI 或本地命令跑：

```bash
uv run pytest
uv run python evals/run_eval.py evals/cases.yaml
```

### 第二阶段：LLM 裁判

1. 对人工 case 增加 judge rubric。
2. 保存 judge JSON 结果到 `evals/results/`。
3. 对每次 prompt/tool 改动比较 pass rate 和平均分。

### 第三阶段：轨迹平台化

1. 接 LangSmith trace。
2. 用 AgentEvals 增加 trajectory match 和 LLM trajectory judge。
3. 对不同模型、prompt、工具策略做 A/B。

## 当前最应该补的用例

1. `ToolMessage` 不得作为 `助手:` 正文输出。
2. `read_file` 404 不得打印 OpenSandbox traceback。
3. 新文件可直接 `write_file` 创建。
4. 已有文件未读不能覆盖。
5. `search_web` 结果是多条短摘要，`fetch_web` 才返回完整正文。
6. 普通问答不创建沙箱。
7. `/resume` 后历史消息能恢复，但沙箱文件系统不承诺恢复。

## 参考资料

- LangSmith 文档：评估 LangGraph graph 时 async 节点需要使用 `aevaluate`。
- LangSmith / AgentEvals：提供 trajectory evaluator，可评估工具调用路径和最终输出。
- OpenAI Cookbook 的 tools evaluation 示例可作为 grader 设计参考；如果后续迁到 OpenAI 原生评测 API，实施前需要重新确认最新官方接口。
- DeepEval：常用 LLM-as-judge 框架，支持 G-Eval 等主观质量评分方式。
- Ragas：除 RAG 指标外，也提供 AgentGoalAccuracy、ToolCallAccuracy 等 agent 相关指标。
- OpenAI Evals：适合标准化批量评测和模型裁判，但本项目第一阶段不必强依赖。
