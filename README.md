# MapleStory Knowledge Agent（冒险岛知识库 AI Agent）

一个基于 FastAPI 与原生流式 Function Calling 构建的冒险岛（MapleStory）游戏知识库问答 Agent，集成了多步 ReAct 工具编排、本地 BM25 文档检索、SQLite BOSS 数值查询与 SSE 流式 Web 对话界面。

---

## 核心特性

- **原生流式 ReAct 编排**（`backend/agent/`）
  - 手写流式 `delta.tool_calls` 增量拼包、`assistant.tool_calls` 与 `ToolMessage` 严格 ID 配对。
  - 工具并发执行与单步去重；三维预算控制（最大工具轮次、字符预算、墙钟时间）及收口保留机制（预算耗尽前剥离 `tools` 强制总结）；证据无增量停滞检测（`no_progress`）。
  - 支持外部中断的取消传播（推送 `aborted` 事件并标记 `interrupted` trace）。
- **上下文投影与前缀稳定**（`backend/conversation/`）
  - 按原子消息组（`user` / `assistant + tool`）执行滑动窗口裁剪与 `tool_call_id` 配对不变式校验。
  - 保证跨轮请求前缀逐字节稳定，最大化云端 LLM Prompt Caching 命中率。
- **本地知识检索与 BOSS 数值库**（`backend/knowledge/`、`backend/tool/`）
  - 本地 Markdown 知识库按标题层级分块，结合 BM25 词法打分与标题加权检索，文件变更后按 mtime 指纹自动重建索引。
  - 只读加载 `db/robot.db` 中的 BOSS 数值与别名索引，支持多阶段血量、护盾、防御率与 ARC/AUT 精确查询。
- **全链路可观测性**（`backend/observability/`）
  - 按单轮请求落盘 `TurnTrace`（默认写入 `./turn/`），记录 LLM/Tool Span 耗时、首字延迟（TTFT）、Token 用量与 `cached_tokens`。

---

## 目录结构

```text
maplestory_qa/
├── backend/
│   ├── main.py              # FastAPI 入口、SSE 接口与静态页挂载
│   ├── config.py            # Pydantic Settings 配置项（读取 .env）
│   ├── models.py            # 消息与工具定义模型
│   ├── agent/               # Orchestrator / ReAct 循环 / 工具并发执行器
│   ├── conversation/        # 会话管理与上下文投影裁剪
│   ├── knowledge/           # Markdown 分块、BM25 检索与 SQLite BOSS 数值库
│   ├── llm/                 # OpenAI 兼容流式 LLM 客户端
│   ├── observability/       # TurnTrace / LLMSpan 追踪落盘
│   ├── prompts/             # System Prompt
│   └── tool/                # ToolDispatcher 与工具注册实现
├── frontend/                # Web 聊天静态页面
├── knowledge/               # Markdown 游戏知识文档
├── db/                      # BOSS 数值只读数据库（robot.db）
├── docs/                    # 架构演进路线图与学习进度检查点
├── smoke_retrieval.py       # 检索与工具契约冒烟测试
├── smoke_orchestrator.py    # 编排循环、预算、取消与投影冒烟测试
├── run.py                   # 快捷启动脚本
└── requirements.txt         # Python 依赖清单
```

---

## 快速开始

### 1. 创建虚拟环境并安装依赖

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置环境变量

在项目根目录创建 `.env` 文件（兼容 OpenAI 接口协议的云端模型，如 DeepSeek、通义千问等）：

```env
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

更多可选预算、检索与计费配置项见 `backend/config.py`。

### 3. 启动服务

推荐开发模式启动（默认监听 `http://127.0.0.1:8000`）：

```powershell
uvicorn backend.main:app --reload
```

或使用快捷启动脚本（监听 `http://127.0.0.1:8080`）：

```powershell
python run.py
```

启动后在浏览器访问对应地址即可打开聊天界面。

---

## HTTP 接口

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/health` | 健康检查 |
| `POST` | `/api/chat/stream` | 流式对话（SSE，推送 `token` / `tool_call` / `tool_result` / `done` / `aborted` / `error` 等事件） |
| `POST` | `/api/chat/clear` | 清空指定 `conversation_id` 的会话历史 |

---

## 冒烟测试

仓库内置了无外部 API 依赖的本地冒烟测试（使用 Mock LLM 与本地知识库），修改核心逻辑后可执行验证：

```powershell
# 检索形状、预算与工具层契约测试（5 项）
python smoke_retrieval.py

# 编排循环、三维预算、去重、取消传播与上下文投影测试（18 项）
python smoke_orchestrator.py
```

也可直接从命令行调试知识库检索：

```powershell
python -m backend.knowledge.retrieval --query "虎影 Bravado 技能效果" --top 5
```

---

## 知识库文档格式

知识文档存放于 `knowledge/` 目录下，采用带 YAML Front-Matter 的 Markdown 格式：

```markdown
---
id: flame-slash
title: 怒焰斩
type: skill
source: 手工整理自游戏 Wiki
tags:
  - 狂战士
  - 技能
  - 伤害
---

# 技能效果

怒焰斩基础倍率为 320%。

# 怒气加成

- 怒气 0 到 49：无额外加成。
- 怒气 50 到 79：最终倍率提高到 380%。
```

---

## 演进路线

本项目正在按阶段持续演进（强类型 Pydantic 工具层、Hybrid RAG + Rerank、上下文压缩与 Prompt Caching、StateGraph / LangGraph 编排、长期记忆、HITL 安全护栏与 MCP 协议化），详细规划与进度见：

- [演进路线图](docs/LEARNING_ROADMAP.md)
- [当前进度检查点](docs/LEARNING_PROGRESS.md)
