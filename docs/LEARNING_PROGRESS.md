# Agent 学习与开发进度检查点（LEARNING_PROGRESS）

> **使用说明**：每次新开会话，直接对 AI 说 **“继续今晚的学习任务”**，AI 会读取本文件自动接上进度。每完成一个微切片（代码通过 + 答完 2 道面试追问），在此更新状态并随代码一起 `git commit`。

---

## 📍 当前状态快照

- **当前所处阶段**：`Phase 1：现代 Hybrid RAG 混合检索与重排`
- **当前微切片**：**`P1-S1：接入轻量 Embedding（fastembed ONNX / API）与带指纹增量缓存的本地向量索引`**（状态：`⏳ 待开工`）
- **预计耗时**：90–120 分钟（1–2 个工作日晚间）
- **最新已完成微切片**：`P0-S4`（**Phase 0 正式收官**！已完成 `<150` 行核心逻辑的 `my_eval/eval.py`、15 题基线报告 `my_eval/result_2026-12-18_002854.md` 与面试追问，待提交 Commit）

---

## 🛠️ 下一晚任务卡详情（P1-S1）

迈入 **Phase 1：Hybrid RAG** 第一步——在不破坏现有 `Bm25Index` 的前提下，为知识库片段（`KnowledgeChunk`）接入轻量向量检索底座与增量缓存：

1. **核心开发目标**：
   - 封装统一的 `EmbeddingProvider` 接口，支持**本地 CPU ONNX（`fastembed`，推荐 `BAAI/bge-small-zh-v1.5`）**与**云端 OpenAI 兼容 Embedding API** 双后端切换（通过配置项控制，零独显/驱动折腾）；
   - 实现 `VectorIndex`（基于 `numpy` 归一化矩阵点积算余弦相似度即可，千级 chunk 毫秒级检索，无需引入重型向量库）；
   - 为向量索引建立**基于文档/chunk 内容指纹（hash）的本地持久化缓存**（如 `.cache/vector_index/`），仅当语料变更时才重新计算 Embedding，避免每次启动/评测重复编码；
   - 编写单测/冒烟脚本验证：冷启动构建缓存 → 热启动毫秒加载 → 语义查询召回（如口语/近义词查询能命中正确 chunk）。
2. **本切片验收闭环**：
   - [ ] 用户亲手完成 `EmbeddingProvider` + 带指纹缓存的 `VectorIndex` 并跑通冒烟验证
   - [ ] AI 完成 `git diff` Code Review（重点看批量编码分片、归一化、缓存失效一致性、维度校验）
   - [ ] 完成本切片 **2 道面试官深挖追问**（主题：Embedding 维度/余弦相似度与归一化、向量索引增量更新与模型切换时的缓存失效策略）
   - [ ] 提交 Commit，推进至 `P1-S2`（手写 RRF 倒数秩融合）

---

## 🗺️ 16 周微切片总进度表

### Phase 0：强类型工具层重构与自建极简评测（第 1–2 周）
- [x] **P0-S1**：清理历史死代码 + 修复 `execution.py` / `models.py` / `boss_db.py` 4 处隐患
- [x] **P0-S2**：函数类型注解 + Pydantic 动态生成 `ToolDispatcher` JSON Schema
- [x] **P0-S3**：Pydantic `ValidationError` 参数校验失败转 `ToolMessage` 模型自愈闭环
- [x] **P0-S4**：亲手编写 `<150` 行极简评测脚本 `my_eval.py`（15 道核心题跑分对比）

### Phase 1：现代 Hybrid RAG 混合检索与重排（第 3–5 周）
- [ ] **P1-S1**：接入轻量 Embedding（`fastembed` ONNX / API）与带指纹增量缓存的本地向量索引 *(下一晚)*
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
- **P0-S3（2026-12-17）**：用 `args_model.model_validate` 替换 `dispatcher.py` 旧键名检查，补齐非法 JSON / 非 `dict` / 空串边界，用 `getattr` 浅解包保留嵌套 dataclass/BaseModel 对象类型，编写 `_format_validation_error` 去噪格式化回灌；顺手修复 `execution.py` 仅对成功调用写入 `tool_seen` 去重；新增 `tests/test_dispatcher_validation.py`（含 `FakeLLM` + `run_loop` 自愈闭环），全套测试全绿。
  - **面试复盘**：准确答出全局步数预算收口、按工具维护连续错参计数器的优化方向，以及宽松模式省 Token/步数的核心收益；**需强化点**：① 区分“在 `ToolMessage` 里提示别再调（软约束）”与“达阈值后从下一轮 `tools` Schema 动态剔除该工具（协议层硬熔断）”，并留意 `stall_rounds` 在 `seen_evidence` 为空时不触发的边界；② 精准掌握 **Pydantic v2** 行为差异（v2 默认不再把 `float`/`int` 隐式转 `str`，真正的高危宽松转换是 `bool`/`int` 互转如 `True -> 1`、`datetime` 把纯数字 `20261217` 当 Unix 秒数解析等），工程上采用“全局默认宽松 + 高危字段 `Annotated[T, Strict()]` 局部严格”的混合策略。
- **P0-S4（2026-12-18）**：亲手编写 `my_eval/eval.py`（覆盖单点/BOSS/多跳/别名/拒答共 15 题），通过 `asyncio.Semaphore(3)` 并发消费 `Orchestrator.run()` 事件流并产出 Phase 0 基线报告 `my_eval/result_2026-12-18_002854.md`（15/15 通过，均耗时 `6547ms`，P95 `10658ms`，暴露出多跳题 48k Input Tokens 膨胀、别名题靠 3 步绕路、幻觉探针 6 轮过度探索等真实信号）。编码中踩并修复了 `async for` + `event.payload` 解包、`work()` 漏 `await`、`dataclass` 可变默认值 `field(default_factory=dict)`、P95 排序、秒/毫秒换算、`UsagePayload.spans` 提取 `cached_tokens`/`ttft_ms` 等典型工程坑。
  - **面试复盘**：准确区分 Recall（召回）与 Faithfulness（忠实度），提出出处引用核验思路，并能通过多次评测置信区间与“厂商并发上限 ÷ 单用例并发”控制压测；**需强化点**：① 关键词断言的“假绿”还包括**否定颠倒、参数记忆偷跑/夹带编造、文档级命中≠片段级命中、以及假引用**，工业界用“检索指标 + 规则防线 + **LLM-as-a-Judge / NLI 原子陈述忠实度核验** + 人工校准”分层补齐；② A/B 对比的**非确定性控制**（`temperature=0`、固定模型快照、Pass@k / Pass^k）与**指标去噪**（按 Span 拆解剥离网络波动，优先盯**结构性指标如步数/Tool Calls/Input Tokens/本地检索耗时**；用 P50 中位数防毛刺；同一时段交错跑 A/B 并警惕 `cached_tokens` 预热偏差）。
