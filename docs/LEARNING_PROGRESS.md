# Agent 学习与开发进度检查点（LEARNING_PROGRESS）

> **使用说明**：每次新开会话，直接对 AI 说 **“继续今晚的学习任务”**，AI 会读取本文件自动接上进度。每完成一个微切片（代码通过 + 答完 2 道面试追问），在此更新状态并随代码一起 `git commit`。

---

## 📍 当前状态快照

- **当前所处阶段**：`Phase 0：强类型工具层重构与自建极简评测`
- **当前微切片**：**`P0-S1：清理历史包袱与修复 4 处工程隐患`**（状态：`⏳ 待开工`）
- **预计耗时**：45–60 分钟（1 个工作日晚间）
- **最新已完成基线 Commit**：`9e163b8`（注：工作区另有少量未提交文件，见下方任务 1）

---

## 🛠️ 当前任务卡详情（P0-S1）

在下一晚用 Pydantic 重构强类型 `ToolDispatcher` 之前，先清理早期死代码并亲手修复 `backend/` 中面试官 Code Review 一眼会挑出的 4 处隐患：

1. **清理工作区半成品与早期淘汰死代码**
   - 检查 `backend/knowledge/retrieval.py` 第 491–524 行未提交的 diff：`seen: frozenset[str] | None = frozenset()` 既无调用方使用，且若传入 `seen=None` 会在 `if c.chunk_id in seen:` 直接抛 `TypeError`。删掉未启用的 `seen` 分支（删掉 `｜章节：` 的瘦身可保留）。
   - 检查早期固定流水线遗留代码：`backend/analysis/query_analyzer.py`（其 import 的 `QueryAnalysis` 已不存在）、`backend/prompts/builder.py`、`backend/knowledge/external_knowledge.py` 及根目录旧版 `app/`，确认无活跃引用后清理干净（用户可自行删除，也可在开场时让 AI 协助删除纯废弃死文件）。
2. **修复并发工具调用的异常吞吐与取消契约**
   - 位置：`backend/agent/execution.py`（约第 125 行 `asyncio.gather(*tasks)`）对比 `backend/agent/loop.py`（约第 199–210 行）。
   - 问题：`loop.py` 按“`executor_results` 中可能混入 `BaseException`”写了 `zip` 配对兜底，但 `execution.py` 漏传了 `return_exceptions=True`。
   - 思考点：开启 `return_exceptions=True` 后，若遇到用户中断触发的 `asyncio.CancelledError`（Python 3.8+ 中它是 `BaseException` 子类而非 `Exception` 子类），它是该被吃进结果列表，还是应当重新抛出以触发 `orchestrator.py` 的 `aborted` 事件？
3. **修复 Pydantic 模型误混用 `dataclasses.field`**
   - 位置：`backend/models.py`（第 1–50 行 `FunctionParameter`）。
   - 问题：`BaseModel` 子类字段误用了标准库 `dataclasses.field(default_factory=...)`，应统一改为 Pydantic `Field(default_factory=...)` 并移除多余导入。
4. **修复 SQLite 连接泄漏与正则/空值边界**
   - 位置：`backend/knowledge/boss_db.py`。
   - 排查点：
     - 第 269 行 `sqlite3.connect(...)` 打开后从未关闭（用 `contextlib.closing` 或 `try...finally` 管理）；
     - 第 82 行 `NUMBER_RE = "(.*?)([K|k|M|m|B|b|T|t|Q|q])"` 字符组 `[...]` 内误写管道符 `|`（会匹配字面量 `|`）；
     - 第 160 行 `shield_m = re.match(...)` 未判空直接 `.group(1)`；
     - 第 58 / 265 行 `_FP` 声明了却未使用（补齐 mtime 热重载或删除死变量）。

**本切片验收闭环**：
- [ ] 用户完成代码修改
- [ ] AI 完成 `git diff` Code Review + 跑通冒烟测试（`smoke_orchestrator.py` & `smoke_retrieval.py`）
- [ ] 完成本切片 **2 道面试官深挖追问**（主题：`asyncio` 并发异常/取消机制 & Agent 工具异常回灌契约）
- [ ] 提交 Commit 并推进至 `P0-S2`

---

## 🗺️ 16 周微切片总进度表

### Phase 0：强类型工具层重构与自建极简评测（第 1–2 周）
- [ ] **P0-S1**：清理历史死代码 + 修复 `execution.py` / `models.py` / `boss_db.py` 4 处隐患 *(当前)*
- [ ] **P0-S2**：函数类型注解 + Pydantic 动态生成 `ToolDispatcher` JSON Schema
- [ ] **P0-S3**：Pydantic `ValidationError` 参数校验失败转 `ToolMessage` 模型自愈闭环
- [ ] **P0-S4**：亲手编写 `<150` 行极简评测脚本 `my_eval.py`（15 道核心题跑分对比）

### Phase 1：现代 Hybrid RAG 混合检索与重排（第 3–5 周）
- [ ] **P1-S1**：接入轻量 Embedding（`fastembed` ONNX / API）与带指纹增量缓存的本地向量索引
- [ ] **P1-S2**：手写 RRF（倒数秩融合）合并 `Bm25Index` 与向量检索
- [ ] **P1-S3**：接入 Cross-Encoder Reranker 精排层 + `TurnTrace` 检索子 Span 计时
- [ ] **P1-S4**：构造 10 道口语/黑话题，跑出 `BM25` vs `Vector` vs `Hybrid+Rerank` 量化对比表

### Phase 2：上下文工程与 Prompt Caching 优化（第 6–7 周）
- [ ] **P2-S1**：在 `my_eval.py` 中接入 `cached_tokens` 命中率观测并审计前缀稳定性
- [ ] **P2-S2**：改造 `projection.py` 实现未引用历史 `ToolMessage` 单行存根折叠（保 `tool_call_id` 配对）
- [ ] **P2-S3**：6–8 轮长对话压测 Token 降幅并构造一例“过度压缩丢细节”反例

### Phase 3：确定性计算协同与 StateGraph / LangGraph 编排（第 8–10 周）
- [ ] **P3-S1**：新增冒险岛确定性计算工具（无视防御 IED 折算 / 星之力期望花费计算）
- [ ] **P3-S2**：拆解 90 行巨型 System Prompt，手写 100 行极简 `StateGraph` + `Router` 分流
- [ ] **P3-S3**：在手写 `StateGraph` 上跑通复杂对比题的 `Planner -> Executor -> Verifier`
- [ ] **P3-S4**：使用 `langgraph` 框架重写状态图，对标工业级 `State` 与 `Reducer` 机制

### Phase 4：会话持久化（Checkpointer）与长期记忆系统（第 11–12 周）
- [ ] **P4-S1**：`ConversationManager` 升级 SQLite 会话持久化（重启不丢历史）
- [ ] **P4-S2**：设计并实现冒险岛玩家语义画像记忆表（区服/主号职业/等级/BOSS 进度提取与注入）
- [ ] **P4-S3**：实现记忆冲突覆写（Upsert/Invalidation）测试（如换主号/进度变更防旧记忆污染）

### Phase 5：人机协同（HITL）、安全护栏与 LLM-as-a-Judge（第 13–14 周）
- [ ] **P5-S1**：新增写操作工具 + 后端 `interrupt` 挂起推送 SSE 审批 + `/api/chat/resume` 原位恢复
- [ ] **P5-S2**：测试文档埋入间接 Prompt Injection 攻击载荷，落实数据隔离与敏感工具权限硬拦截
- [ ] **P5-S3**：升级 `my_eval.py` 增加结构化 Faithfulness LLM-as-a-Judge 并做 20 样本人工一致率校准

### Phase 6：Sub-Agent 上下文隔离、MCP 协议化与求职收官（第 15–16 周）
- [ ] **P6-S1**：实现多职业横向对比并行只读 Sub-Agent + 激活 `parent_span_id` 父子调用树追踪
- [ ] **P6-S2**：用官方 `mcp` SDK 将检索/BOSS 库/计算器封装为标准 MCP Server 并通过 Client 接入
- [ ] **P6-S3**：重写求职级 `README.md` + 提炼简历 STAR 亮点 + 全栈模拟深挖面试

---

## 📓 踩坑记录与面试追问复盘账本

*(每完成一个微切片在此追加 3–5 行记录，作为后期写简历和考前冲刺的一手素材)*

- *(待 P0-S1 完成后写入第一条记录)*
