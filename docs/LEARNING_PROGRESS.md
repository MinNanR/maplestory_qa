# Agent 学习与开发进度检查点（LEARNING_PROGRESS）

> **使用说明**：每次新开会话，直接对 AI 说 **“继续今晚的学习任务”**，AI 会读取本文件自动接上进度。每完成一个微切片（代码通过 + 答完 2 道面试追问），在此更新状态并随代码一起 `git commit`。

---

## 📍 当前状态快照

- **当前所处阶段**：`Phase 0：强类型工具层重构与自建极简评测`
- **当前微切片**：**`P0-S3：Pydantic ValidationError 参数校验失败转 ToolMessage 模型自愈闭环`**（状态：`⏳ 待开工`）
- **预计耗时**：60–90 分钟（1 个工作日晚间）
- **最新已完成微切片**：`P0-S2`（已完成 Code Review、冒烟测试与面试追问，待提交 Commit）

---

## 🛠️ 下一晚任务卡详情（P0-S3）

基于 `P0-S2` 已缓存的 `registered_tool.args_model`，改造 `backend/tool/dispatcher.py` 的 `dispatch()` 参数校验逻辑，打通 **运行时强类型校验 + 结构化自愈闭环**：

1. **核心改造目标**：
   - 在 `dispatch()` 中用 `registered_tool.args_model.model_validate(parameters_json)` 替代当前简陋的 `required_set <= input_set` 键名检查（并妥善处理 `json.loads` 失败或非 `dict` JSON，如模型传了 `[]` 或 `"abc"`）；
   - 捕获 `pydantic.ValidationError`，将其 `e.errors()` 格式化为**面向模型的清晰修正引导**（指明哪个字段错、为什么错、期望类型/合法枚举值是什么），作为 `ToolCallResult(succeeded=False, error_msg=...)` 经 `ToolMessage` 回灌给模型；
   - 确认传给 `func(**validated_data)` 的是经 Pydantic 校验（与安全类型转换）后的合法参数（且严禁把隐藏参数 `max_chars` 放进去）；
   - 补写轻量单测（可用 FakeLLM 或直接测 `dispatcher.dispatch` + 一轮自愈模拟），验证模型第一轮传错类型/非法枚举 → 收到结构化报错 → 第二轮自动修正成功。
2. **本切片验收闭环**：
   - [ ] 用户完成 `dispatch()` 强校验与 `ValidationError` 格式化改造，跑通 `smoke_orchestrator.py`、`smoke_retrieval.py` 及新增自愈单测
   - [ ] AI 完成 `git diff` Code Review
   - [ ] 完成本切片 **2 道面试官深挖追问**（主题：工具自愈循环的退避/防死循环边界、Pydantic 严格模式 `strict=True` vs 宽松类型转换的 Trade-off）
   - [ ] 提交 Commit 并推进至 `P0-S4`

---

## 🗺️ 16 周微切片总进度表

### Phase 0：强类型工具层重构与自建极简评测（第 1–2 周）
- [x] **P0-S1**：清理历史死代码 + 修复 `execution.py` / `models.py` / `boss_db.py` 4 处隐患
- [x] **P0-S2**：函数类型注解 + Pydantic 动态生成 `ToolDispatcher` JSON Schema
- [ ] **P0-S3**：Pydantic `ValidationError` 参数校验失败转 `ToolMessage` 模型自愈闭环 *(下一晚)*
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

- **P0-S1（2026-12-14）**：清理了 `backend/` 下 4 个死文件及 `retrieval.py` 未启用 `seen` 分支；修复了 `models.py` 混用 `dataclasses.field`、`boss_db.py` SQLite 连接未关闭（改用 `contextlib.closing`）与正则 `[K|k...]` 误写 `|` / 未判空；为 `execution.py` 补全 `gather(..., return_exceptions=True)` 及 `CancelledError` 重抛。
  - **面试复盘**：准确答出 `gather` 默认不取消兄弟协程导致孤儿任务、LLM API `tool_call_id` 配对 400 约束、工具失败回灌自愈及 `projection.py` 整组丢弃兜底；**需强化点**：回答 `CancelledError` 被吞的后果时，要补上“取消信号丢失导致 `run_loop` 继续发起下一轮 LLM 请求烧 Token 且无法触发 `aborted` 事件”，以及将并发孤儿任务准确表述为“协程/资源泄漏与部分成功结果丢失”（区分 `TaskGroup` 强取消与 `gather(return_exceptions=True)` 部分失败容忍）。
- **P0-S2（2026-12-15）**：用 `inspect.signature` + `typing.get_type_hints` + Pydantic `create_model` 重构 `ToolDispatcher`，引入冻结 dataclass `_RegisteredTool` 在注册期一次性构建并缓存 `args_model` 与 JSON Schema，替代脆弱正则解析 docstring，并通过 `INTERNAL_PARAMS` 显式隐藏 `max_chars`，冒烟测试 18/18 与 5/5 全绿。
  - **面试复盘**：准确识别出无脑删 `"title"` 会误删名为 `title` 的业务参数、`Literal` 比 description 约束更强、过复杂参数会分散注意力；**需强化点**：① 区分“Pydantic 生成了合法 JSON Schema”与“不同 LLM API 对 `$ref`/`anyOf`/`additionalProperties` 的兼容性差异”（OpenAI Strict Mode 要求 `additionalProperties: false` 且全部字段进 `required`，部分模型不支持 `$ref` 需扁平化或内联展开）；② 用“**Prompt 软约束 vs Constrained Decoding（受限解码 logits mask）硬约束**”精准表达 `enum` 原理，并记住复杂 Schema 还会导致 FSM 状态机编译变慢及过度结构化约束拉低推理质量。
