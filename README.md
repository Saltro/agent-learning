# ReAct 架构实现

这个项目实现了 **ReAct (Reasoning + Acting)** 架构 - 一种让大语言模型在推理和行动之间交替进行的智能 Agent 模式。

## 什么是 ReAct？

ReAct 是 Google 在 2022 年提出的一种 LLM Agent 架构，核心思想是让模型：

1. **Thought (思考)**: 分析问题，制定计划
2. **Action (行动)**: 调用工具执行操作
3. **Observation (观察)**: 查看工具返回结果
4. **Repeat (重复)**: 循环直到得出答案

这种方式显著提升了模型的可解释性和准确性。

## 项目结构

```
├── demo.py              # 原始 LangGraph 示例
├── react_agent.py       # 基于 LangGraph 的 ReAct 实现
├── react_classic.py     # 经典 ReAct 架构实现 (推荐)
└── test_react.py        # ReAct 测试脚本
```

## 功能特性

- 🧠 清晰的 Reasoning-Action-Observation 循环
- 🔍 网络搜索工具
- 🔢 数学计算工具
- 📊 完整的思考轨迹记录
- 🎯 可解释的决策过程

## 快速开始

### 使用 uv (推荐)

1. 安装依赖
```bash
uv sync
```

2. 配置 API Key
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

3. 运行经典 ReAct 实现
```bash
uv run python react_classic.py
```

4. 运行测试
```bash
uv run python test_react.py
```

### 使用 pip

1. 安装依赖
```bash
pip install -r requirements.txt
```

2. 配置 API Key
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

3. 运行
```bash
python react_classic.py
```

## 使用示例

### 经典 ReAct 流程

```
问题: 25 * 4 + 10 等于多少？

步骤 1:
💭 思考: 我需要计算这个表达式。先乘后加。
⚡ Action: Calculate[25 * 4]
👁️ 观察: 100

步骤 2:
💭 思考: 现在加上 10
⚡ Action: Calculate[100 + 10]
👁️ 观察: 110

步骤 3:
💭 思考: 得到最终答案
✅ 最终答案: 110
```

## 获取 API Key

- OpenAI: https://platform.openai.com
- Tavily: https://tavily.com (免费)

## 参考文献

- [ReAct 论文](https://arxiv.org/abs/2210.03629)
- [ReAct 官方网站](https://react-lm.github.io/)