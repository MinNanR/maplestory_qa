# 冒险岛知识库 Agent：代码现状诊断与在职转岗长期规划（16 周定制版）

> **定制基准**
> - **核心目标**：在职求职转岗（兼顾 **“手写底层原理防深挖”** + **“主流工业技术栈对齐 JD 关键词”**，每一阶段直指简历 STAR 亮点与面试高频考点）。
> - **本机硬件**：`Intel Core Ultra 9 285H` + `32 GB 内存` + 核显（Arc 140T）+ NPU（Intel AI Boost）。
> - **时间约束**：工作日每晚 **1–2 小时**（每周约 6–8 小时，周末无整块时间）→ 采用 **“1–2 晚必闭环”的微切片（Micro-Sprint）模式**，总周期约 **15–16 周**。

---

## 一、 本机硬件评估与算力选型结论

本机配置为 **`Intel Core Ultra 9 285H`（16 核）+ `32 GB RAM`**。针对求职转岗与每晚 1–2 小时的时间预算，算力决策如下：

1. **主推理大模型（Agent LLM）→ 坚决继续用云端 API（DeepSeek / 通义千问等）**
   * 本地 7B~14B 量化小模型的复杂多步 Tool-Calling 遵循度远不如云端主力模型，容易干扰对编排架构本身的判断。
2. **向量与重排小模型（Phase 1 的 Embedding & Reranker）→ 本机 CPU + ONNX 完全胜任，零驱动折腾**
   * `bge-small-zh-v1.5` 或 `bge-m3` 级别的向量/重排模型非常轻量，在本项目千级知识片段规模下，直接用 **`fastembed`（底层基于 ONNX Runtime，纯 CPU 推理，免装庞大的 PyTorch GPU 包）** 在 Ultra 9 285H 上单次查询仅需几十毫秒；同时封装一层兼容云端 Embedding/Rerank API（如硅基流动/百炼）的接口即可。
3. **避坑红线：不要花时间折腾 Windows 下的 Intel 核显（IPEX）或 OpenVINO NPU 驱动**
   * 转岗目标是 **Agent 应用与架构工程师**，不是端侧推理底层部署工程师。折腾驱动与算子编译耗时巨大且对 Agent 岗面试零加分。

---

## 二、 起点代码能力盘点（基于 `backend/` 源码）

```mermaid
flowchart LR
    M0["早期原型: 固定意图分类 RAG (已淘汰遗留)"] --> M1["核心成型: 原生 ReAct 循环与三维预算控制 (已完成)"]
    M1 --> M2["工具扩展: 词法 BM25 检索 + SQLite BOSS 查询 (已完成)"]
    M2 --> M3["转岗进阶: 强类型工具 / Hybrid RAG / 状态图 LangGraph / 记忆 / HITL / MCP"]
```

### 1. 已具备的面试差异化底牌
* **原生流式 Function Calling 闭环**（`backend/llm/client.py`、`backend/models.py`）：手写流式 `delta.tool_calls` 按 `index` 拼包、`assistant.tool_calls` 与 `ToolMessage` 严格 ID 配对、流式尾块 `usage` 与首字延迟 `ttft_ms` 采集。
* **生产级 Agent 循环边界控制**（`backend/agent/orchestrator.py`、`backend/agent/loop.py`）：外壳生命周期（SSE 单调 `seq`、取消/异常落盘）与循环解耦；步数/字符/墙钟三维预算 + **预留收口额度（Wrap-up Reserve）剥离 `tools` 优雅总结** + 证据无增量停滞检测（`stall_rounds`）。
* **高质量工具接口设计（ACI）**（`backend/tool/tools_impl/knowledge.py`、`boss.py`、`dispatcher.py`）：粗搜定位与深取分层、`resolve_doc_id` 容错与候选引导、给模型看的 `text` 与给系统统计的 `structured` 分离。

### 2. 起步前需修复的工程短板（Phase 0 解决）
* **异步并发异常契约**：`backend/agent/execution.py` 中 `asyncio.gather(*tasks)` 漏传 `return_exceptions=True`（与 `loop.py` 消费端假设不一致，且需考虑 `CancelledError` 传播）。
* **工具契约缺少运行时强类型校验**：`backend/tool/dispatcher.py` 仅靠正则解析 docstring 且只检查必填项键名，无参数类型校验与自愈；`backend/models.py` 在 Pydantic `BaseModel` 里混用了 `dataclasses.field`。
* **资源管理与遗留死代码**：`backend/knowledge/boss_db.py` 中 `sqlite3.connect` 未关闭、正则 `[K|k|...]` 误写 `|`、`re.match` 未判空；`query_analyzer.py`、`app/` 等早期淘汰代码待清理。

---

## 三、 16 周在职转岗路线图（每晚 1–2 小时微切片）

```mermaid
flowchart TD
    P0["Phase 0 (第1-2周): 强类型工具层重构与自建微评测"] --> P1["Phase 1 (第3-5周): Hybrid RAG 混合检索与 Rerank"]
    P1 --> P2["Phase 2 (第6-7周): 上下文压缩与 Prompt Cache 优化"]
    P2 --> P3["Phase 3 (第8-10周): 确定性计算与 StateGraph / LangGraph 编排"]
    P3 --> P4["Phase 4 (第11-12周): SQLite 会话持久化与玩家长期记忆"]
    P4 --> P5["Phase 5 (第13-14周): HITL 中断审批、安全护栏与 LLM-Judge"]
    P5 --> P6["Phase 6 (第15-16周): Sub-Agent 隔离、MCP Server 与简历收官"]
```

### Phase 0：强类型工具层重构与自建极简评测（第 1–2 周｜约 6–8 晚）
* **学习新知识**：Python `inspect` + **Pydantic 动态 Schema 生成（`create_model` / `TypeAdapter`）**、**Validation Error 自愈循环**（把参数校验错误回灌模型促使其自动修正）、`asyncio` 并发异常与取消传播。
* **微切片清单（每项 1–2 晚）**：
  - **P0-S1**：清理 `app/`、`query_analyzer.py` 等死代码及工作区半成品；修复 `execution.py`、`models.py`、`boss_db.py` 的 4 处已知隐患。
  - **P0-S2**：用函数类型注解 + Pydantic 重构 `ToolDispatcher` 的 Schema 生成，支持 `Literal` 枚举、嵌套对象与默认值。
  - **P0-S3**：实现参数校验自愈闭环——捕获 `ValidationError` 转为结构化修正引导作为 `ToolMessage` 回灌，写单测验证模型下一轮自动改对。
  - **P0-S4**：亲手编写 `<150` 行极简评测器 `my_eval.py`（精选 15 道核心题，并发跑题 → 统计延迟/Token/引用命中 → 输出 Markdown 对比表），彻底掌握评测主动权。
* **🎯 面试考点**：“如何保证大模型 Function Calling 传参合法性？传错类型或非法枚举时如何实现自愈？”

### Phase 1：现代 Hybrid RAG 混合检索、跨语言与黑话治理（第 3–5 周｜约 10–12 晚）
* **学习新知识**：**多语言 Dense Embedding 跨语言检索**、Chunk 粒度语义稀释、**Hybrid Search + RRF（倒数秩融合 $\sum \frac{1}{k + \text{rank}}$）**、**领域黑话词典 Query Expansion & 双语改写**、**Bi-Encoder 粗召回 vs 多语言 Cross-Encoder Reranker 精排**、索引与展示分离（Index-Display Separation）。
* **微切片清单（每项 1–2 晚）**：
  - **P1-S1**：接入**多语言 Embedding**（本地 ONNX CPU 如 `intfloat/multilingual-e5-small` 或云端多语言 API 双支持），为 `KnowledgeChunk` 建立带内容指纹与模型标识的本地增量向量索引，打通中英混排/英文技能文档的跨语言召回。
  - **P1-S2**：手写 RRF 融合器合并 `Bm25Index` 与多语言向量检索，并接入轻量**冒险岛领域黑话/别名词典（Glossary）**实现确定性 Query Expansion（解决如“嘴炮 → 激光吐息”等强领域黑话失配），辅以工具双语关键词引导。
  - **P1-S3**：接入**多语言 Reranker** 精排层（Top-25 粗召回 → Top-6 精排），并在 `TurnTrace` 中记录双路召回与重排子 Span 耗时。
  - **P1-S4**：构造 10 道覆盖**玩家黑话（如卡洛斯“嘴炮”）与中英跨语言技能查询**的评测题，用 `my_eval.py` 跑出 `纯 BM25` vs `多语言 Vector` vs `Hybrid + 黑话扩展 + Rerank` 量化消融对比表（沉淀简历核心指标数据）。
* **🎯 面试考点**：“中英文混排文档 + 垂直领域黑话导致检索失配如何系统治理？为什么有了向量检索还要保留 BM25？两路分数分布不同为什么要用 RRF？Reranker 为什么不直接全库跑？”

### Phase 2：上下文工程与 Prompt Caching 优化（第 6–7 周｜约 6–8 晚）
* **学习新知识**：**KV Cache / Prompt Caching 前缀匹配原理**、Lost in the Middle（中间迷失效应）、**Observation Masking（旧轮工具大输出按价值折叠）**、工作记忆便签（Scratchpad）。
* **微切片清单（每项 1–2 晚）**：
  - **P2-S1**：基于 `trace.py` 已有的 `cached_tokens`，在 `my_eval.py` 中增加多轮对话 Prompt Cache 命中率与成本折算观测，审计前缀稳定性。
  - **P2-S2**：改造 `projection.py` 实现跨轮工具输出分级折叠——保留最新轮及被历史答案 `[doc_id#seq]` 引用过的 `ToolMessage`，将未被引用的旧大块输出折叠为单行索引存根（严格保持 `tool_call_id` 配对不断裂）。
  - **P2-S3**：用 6~8 轮长追问压测折叠前后的 Input Tokens 降幅与准确率，并故意构造一例“折叠过猛丢细节”的反例理解压缩边界。
* **🎯 面试考点**：“长对话/多步工具调用导致 Token 爆炸和首字变慢，除了硬截断最近 N 轮，工程上如何精细治理上下文并保住 Prompt Cache？”

### Phase 3：确定性计算协同与状态图编排 StateGraph / LangGraph（第 8–10 周｜约 10–12 晚）
* **学习新知识**：**Workflow vs Autonomous Agent 选型边界**、神经符号协同（将复杂公式/概率期望卸载给确定性代码工具）、**Router / Plan-and-Execute 模式**、**显式状态图（State + Node + Conditional Edge）**。
* **微切片清单（每项 1–2 晚）**：
  - **P3-S1**：编写冒险岛确定性计算工具（如无视防御 IED 真实伤害折算器 / 星之力强化期望花费模拟器），根治 LLM 多乘区心算幻觉。
  - **P3-S2**：拆解臃肿的 90 行 `SYSTEM_PROMPT`，手写 100 行极简 `StateGraph` 引擎，实现 `Router` 分流（闲聊拒答 / 单点快查 / 复杂多跳对比），按需挂载精简 Prompt 与工具子集。
  - **P3-S3**：在自研 `StateGraph` 上实现复杂对比题的 `Planner -> Executor -> Verifier` 子流程。
  - **P3-S4**：引入工业标准框架 **`langgraph`** 重写上述状态图，对比手写状态机与 LangGraph `StateGraph` / `Annotated` Reducer 的设计差异。
* **🎯 面试考点**：“工具越来越多导致单 ReAct 循环与 System Prompt 膨胀失控怎么办？LangGraph 和普通 `while` 循环本质区别是什么？”

### Phase 4：会话持久化（Checkpointer）与长期记忆系统（第 11–12 周｜约 6–8 晚）
* **学习新知识**：**Context vs Session State vs Long-Term Memory 三层分离**、SQLite Checkpointer 断点恢复、**用户语义画像（Semantic Memory）提取、冲突覆写（Upsert/Invalidation）与遗忘策略**。
* **微切片清单（每项 1–2 晚）**：
  - **P4-S1**：将 `ConversationManager` 从内存 `dict` 升级为 SQLite 持久化存储，支持服务重启恢复历史会话（前端补充极简会话切换列表）。
  - **P4-S2**：设计冒险岛玩家长期画像记忆表（区服 KMS/GMS/CMS、主号职业、等级、面板/BOSS 进度），实现记忆提取与按需注入。
  - **P4-S3**：实现记忆冲突更新与隔离测试（例如玩家改换主号职业或更新进度时，准确覆写旧槽位而非保留矛盾事实污染推荐）。
* **🎯 面试考点**：“如何设计跨会话长期记忆？用户信息变更产生记忆冲突时，如何防止旧记忆污染后续回答？”

### Phase 5：人机协同（HITL）、安全护栏与 LLM-as-a-Judge（第 13–14 周｜约 6–8 晚）
* **学习新知识**：**工具读写权限分级**、**Human-in-the-Loop（执行挂起 `interrupt` 与原位恢复 `resume`）**、**间接提示词注入（Indirect Prompt Injection）纵深防御**、**LLM-as-a-Judge（Faithfulness 忠实度语义核验与判官校准）**。
* **微切片清单（每项 1–2 晚）**：
  - **P5-S1**：新增写副作用工具（如“更新玩家档案 / 保存周常打王计划”），打通后端挂起推送 `approval_required` SSE 事件 → 前端确认 → `/api/chat/resume` 原位恢复执行闭环。
  - **P5-S2**：在测试知识片段中埋入间接 Prompt Injection 恶意指令进行红蓝对抗，落实数据隔离标签与敏感工具权限硬拦截。
  - **P5-S3**：升级 `my_eval.py` 增加基于结构化输出的 **Faithfulness LLM Judge**，并用 20 条人工标注样本校准判官一致率。
* **🎯 面试考点**：“Agent 调用高风险写接口时如何实现人工审批中断与原位恢复？如何评测 Agent 幻觉率？LLM-as-a-Judge 有哪些固有偏见、怎么校准？”

### Phase 6：Sub-Agent 上下文隔离、MCP 协议化与求职收官（第 15–16 周｜约 6–8 晚）
* **学习新知识**：**Orchestrator-Workers 多智能体模式（核心解决单上下文窗口污染）**、分布式父子 Span 追踪、**MCP (Model Context Protocol) Server/Client 标准协议开发**。
* **微切片清单（每项 1–2 晚）**：
  - **P6-S1**：针对“多职业横向深度评测”场景，实现主控并发拉起多个只读隔离上下文的 Sub-Agent 各自深读文档并返回精炼摘要；激活 `trace.py` 预留的 `parent_span_id` 串联父子调用树。
  - **P6-S2**：用官方 `mcp` Python SDK 将“冒险岛混合检索 + BOSS 数据库 + 伤害计算器”封装为标准 **MCP Server**，通过 MCP Client 接入主系统。
  - **P6-S3**：求职资产收官——重写面向面试官的专业级 `README.md`（架构演进图、核心 Trade-off、量化评测对比表），提炼简历 STAR 项目经历 Bullet Points，进行全栈模拟深挖面试。
