# LangGraph 极简实用 Demo

一个简单但实用的 LangGraph Agent，能够搜索网络并总结信息。

## 功能

- 搜索网络获取最新信息
- 使用 LLM 总结搜索结果
- 简单的对话交互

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

3. 运行
```bash
uv run python demo.py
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
python demo.py
```

## 获取 API Key

- OpenAI: https://platform.openai.com
- Tavily: https://tavily.com (免费)