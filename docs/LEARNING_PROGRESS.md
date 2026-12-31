# Agent 学习与开发进度检查点（LEARNING_PROGRESS）

> **使用说明**：每次新开会话，直接对 AI 说 **“继续今晚的学习任务”**，AI 会读取本文件自动接上进度。每完成一个微切片（代码通过 + 答完 2 道面试追问），在此更新状态并随代码一起 `git commit`。

---

## 📍 当前状态快照

- **当前所处阶段**：`Phase 3：确定性计算协同与 StateGraph / LangGraph 编排`
- **当前微切片**：**`P3-S1：新增冒险岛确定性计算工具（无视防御 IED 折算 / 星之力期望花费计算）`**（状态：`⏳ 待开工`）
- **预计耗时**：1 晚（1.5~2 小时）
- **最新已完成微切片**：`P2-S3`（**Phase 2 收官！** 亲手编写 `my_eval/eval_folding.py` 跑通 7 轮主题漂移长对话 `theme-drift` 与 5 轮反例 `fold_keep_recent_groups` 的 `fold=False` vs `fold=True` 量化 A/B 压测，产出 `my_eval/eval_result/folding_result_2026-12-31_145425.md`，实测证实“每轮滑动折叠”总 Input 降 18.1% 但 Uncached 反涨 13.5%、T3–T7 轮轮成本反涨 +2.8%~+22.2%，并在反例 T4 抓到漏答 `Immortal Flame`/`Erda Nova`/`诅咒第3层` 与证据边界放松的真实退化；待提交 P2-S3 Commit）

---

## 🛠️ 下一晚任务卡详情（P3-S1）

正式进入 **Phase 3（神经符号协同与状态图编排）**！第一晚聚焦“把 LLM 不擅长的多乘区/概率期望计算卸载给确定性代码工具”，根治冒险岛数值类问答的心算幻觉：

1. **核心开发目标**：
   - **设计并实现 2 个强类型确定性计算工具**（新建 `backend/tool/tools_impl/calculator.py` 并注册到 `ToolDispatcher`，复用 Phase 0 的 Pydantic 强类型参数校验与自愈机制）：
     1. **无视防御（IED）乘算与对 BOSS 实际伤害倍率折算器**（`calculate_ied`）：支持传入多条 IED 来源列表（如 `[30, 30, 40]`，乘算公式 $1 - \prod(1 - r_i)$）+ 目标 BOSS 防御率（如 300% / 380%，可与 `boss_db` 联动）+ 可选“新增一条 X% IED 后的最终伤害提升百分比”边际收益计算；
     2. **星之力（Star Force）强化期望花费 / 损毁概率计算器**（`calculate_starforce` 或等价高价值公式工具，如 AUT/SAC 增伤倍率计算）：用确定性数学/马尔可夫链或精确递推公式计算期望金币与平均炸星次数（禁止模型心算）；
   - **工具返回结构化推理依据**：返回 `text`（含公式代入过程与最终结果，方便模型直接引用不二次心算）与 `structured`（原始数值），并在 `tests/test_calculator_tools.py` 中编写边界单测（如 IED > 100%、空列表、BOSS 防御 380% 导致伤害归零等）。
2. **本切片验收闭环**：
   - [ ] 实现并注册至少 2 个冒险岛确定性计算工具（`calculate_ied` + 星之力/AUT 计算器），接入 Pydantic 参数校验
   - [ ] 通过 `tests/test_calculator_tools.py` 单元测试 + 真实端到端问答冒烟（验证模型调用计算器而非心算）
   - [ ] AI 完成 Code Review
   - [ ] 完成本切片 **2 道面试官深挖追问**（主题：神经符号协同的边界划分、如何防止 LLM 拿到确定性工具结果后仍“二次心算/篡改数字”）
   - [ ] 提交 Commit 并推进至 `P3-S2`（拆解 90 行巨型 System Prompt，手写极简 `StateGraph` + `Router` 分流）

---

## 🗺️ 16 周微切片总进度表

### Phase 0：强类型工具层重构与自建极简评测（第 1–2 周）
- [x] **P0-S1**：清理历史死代码 + 修复 `execution.py` / `models.py` / `boss_db.py` 4 处隐患
- [x] **P0-S2**：函数类型注解 + Pydantic 动态生成 `ToolDispatcher` JSON Schema
- [x] **P0-S3**：Pydantic `ValidationError` 参数校验失败转 `ToolMessage` 模型自愈闭环
- [x] **P0-S4**：亲手编写 `<150` 行极简评测脚本 `my_eval.py`（15 道核心题跑分对比）

### Phase 1：现代 Hybrid RAG 混合检索、跨语言与黑话治理（第 3–5 周）
- [x] **P1-S1**：接入多语言 Embedding（`fastembed` ONNX / API）与带指纹增量缓存的本地向量索引
- [x] **P1-S2**：手写 RRF（倒数秩融合）合并 `Bm25Index` 与向量检索 + 轻量领域黑话词典 Query Expansion
- [x] **P1-S3**：接入多语言 Cross-Encoder Reranker 精排层 + `TurnTrace` 检索子 Span 计时
- [x] **P1-S4**：构造 10 道黑话/跨语言查询题，跑出 `BM25` vs `Vector` vs `Hybrid+黑话+Rerank` 量化消融表

### Phase 2：上下文工程与 Prompt Caching 优化（第 6–7 周）
- [x] **P2-S1**：在 `my_eval.py` 中接入 `cached_tokens` 命中率观测并审计前缀稳定性
- [x] **P2-S2**：改造 `projection.py` 实现未引用历史 `ToolMessage` 单行存根折叠（保 `tool_call_id` 配对）
- [x] **P2-S3**：6–8 轮长对话压测 Token 降幅并构造一例“过度压缩丢细节”反例

### Phase 3：确定性计算协同与 StateGraph / LangGraph 编排（第 8–10 周）
- [ ] **P3-S1**：新增冒险岛确定性计算工具（无视防御 IED 折算 / 星之力期望花费计算） *(下一晚)*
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
- **P1-S1（2026-12-21）**：亲手实现 `backend/knowledge/embedding.py`（`FastEmbedProvider` 默认中英双语 `jinaai/jina-embeddings-v2-base-zh` + `OpenAICompatEmbeddingProvider` 双后端、安全 L2 归一化与 `e5` 非对称前缀）及 `backend/knowledge/vector_index.py`（`model_id` 哈希目录隔离 + 逐 chunk SHA-256 增量复用 + 临时文件原子写盘 + 脏缓存自愈）；通过 `tests/test_vector_index.py` 离线单测与全库 5066 chunk 真实跨语言冒烟（冷启动 `510s` → 热启动 `70.6ms`，7200× 加速；纯中文查复活冷却直接捞出英文 `Resurrection` 进 Top-3）。编码中主动查 `fastembed` 源码确认内置模型与前缀行为，并排查修复了 Windows 文件占用 `replace`（必须在 `with` 外）、冒号非法目录名、单元素元组 `(self._dim,)`、`np.isnan` 判空等典型坑。
  - **面试复盘**：准确理解非对称前缀对长短文本语义空间的区分、`content_hash` 在内容改版时精准失效的价值、以及 `float32` 内存线性估算；**需强化点**：① Bi-Encoder 局限要用“**单向量信息压缩瓶颈 + 查询与文档编码期零 Cross-Attention 交互导致关键局部词被平均池化稀释**”精准表达；② 缓存防云端静默升级可补充 **Canary Probe（金丝雀探针向量余弦相似度校验）**，且 `content_hash` 还能在插入/删除段落导致 `seq` 整体偏移时保住未改片段的 100% 复用；③ 规模算账注意 500 万条（1000×）为 ~15 GB 而非 148 GB，除内存外 **CPU 线性扫描延迟 `O(N·D)`** 也是瓶颈，演进路径对标 **ANN（HNSW / IVF-PQ）+ 量化（SQ/BQ + Rescoring）+ 专业向量库（FAISS / Qdrant mmap / Milvus）**，避免在线重算文档向量。
- **P1-S2（2026-12-25）**：分 Part A / Part B 两晚亲手实现 `backend/knowledge/hybrid.py`（`rrf_fuse`）、`backend/knowledge/glossary.py`（10 条冒险岛黑话词典 + 含 ASCII 词边界防误匹配与保序去重的 `expand_query`）、`backend/config.py` 三模式开关及 `backend/knowledge/retrieval.py` 混合检索与懒加载降级接入（含 `doc_ids` 下推与文档分从混合结果反推）；真实全库冒烟中 `"卡洛斯嘴炮机制"` 在三模式下全部将 `kalos#5` 精准顶到第 1 名。编码中排查修复了 `sorted()` 未接返回值、单元素元组漏逗号、`FMA` 一词多指导致的 Query Drift 语义稀释、`_VECTOR_INDEX` 漏写回全局缓存、`monkeypatch` 每次 `new` 新实例造成假绿测试等典型工程坑。
  - **面试复盘**：非常精准地从概率分布形状（BM25 零膨胀右偏长尾 vs 余弦单峰集中）阐明 RRF 优势，并准确指出 RRF 缺乏绝对置信度时在零命中场景的短板与前置阈值过滤思路；**需强化点**：① Min-Max 归一化除分布不对齐外，还有“单条或全低分时强行拉出满分 1.0”的边界缺陷；RRF 丢置信度的工业界标配补救是**前置阈值过滤 + 后接 Cross-Encoder Reranker 精排校准（P1-S3）**；② 规则词典 vs LLM Query Rewrite 的核心分界线是“**是否依赖上下文消歧/指代补全**”（确定性别名用词典 <1ms 兜底，多轮指代/一词多指如 `FMA` 才上 LLM）；③ 控 LLM 改写延迟用“小模型 + 按需触发 + 融入 Agent Tool-Call 生成”，控改写幻觉/Query Drift 的核心铁律是**“保留原始 Query 参与 RRF 融合保底 + 垂直专有名词库慎用 HyDE + 后置 Reranker 以原始 Query 为锚点打分”**。
- **P1-S3（2026-12-26）**：周六单日完整拿下双后端 `backend/knowledge/reranker.py`（`FastEmbedRerankerProvider` 默认 `BAAI/bge-reranker-v2-m3-int8` 含数值稳定分段 Sigmoid 归一化 + `ApiRerankerProvider` 兼容 `/v1/rerank` HTTP 契约）、`backend/observability/trace.py`（`ContextVar` 跨 `asyncio.to_thread` 透传 `bind_trace`、`wall_ms` 排除嵌套 `KIND_RETRIEVAL` 防重复累加、`summary()` 补齐 `span_id`/`parent_span_id`）、`execution.py`/`loop.py` 绑定以及 `retrieval.py` 两阶段精排与运行时异常降级；`tests/test_reranker.py` 8/8 与 `test_dispatcher_validation.py` 全绿；全库真实重排冒烟中 `"卡洛斯嘴炮机制"` 将噪声 `seren#5` 踢出 Top-5、`kalos#8` 从第 5 跃升第 2（`0.956 / 0.565` 清晰置信度断层），`TurnTrace` 精准暴露出本地 CPU 重排 `4214ms` 瓶颈（`bm25 67ms` / `vector 167ms` / `rrf 0ms`）。编码中排查修复了布尔取反优先级反转、`mode_id`/`model_id` 抽象属性拼写不一、云端 API 二次 Sigmoid、`ContextVar` 冒号误写等号、`if/if` 贯穿覆盖 `stage1`、`try` 未包住 `reranker.rerank()`、`rerank_indices[idx]` 错索引等典型坑。
  - **面试复盘**：准确答出 Cross-Encoder 词级交互优势、动态长度/候选池折中、切换云端 GPU API 加速，以及**阈值过高在 Agent 循环中引发“证据不足→触发更多检索轮次”负反馈**的精彩洞察；**需强化点**：① 严防概念混淆——Pointwise Cross-Encoder 是逐对 `[CLS] q [SEP] d_i [SEP]` 独立打分，不存在“全库放一起稀释注意力”，不能跑全库的根本原因是**无法离线预计算文档向量 + 每次查询需跑 `O(N)` 次 Transformer 前向推理**（5066 条 ≈ 17 分钟）；② 记住自注意力延迟公式 **`O(N·L²)`**（截短单段长度 $L$ 比减候选数 $N$ 省得更快）；③ 区分“阈值截断省的是**下游 LLM 的输入 Token 与噪声**，不省 Reranker 本身耗时”，且不同查询/跨语言分数标定漂移大，工程上要用**相对断崖截断 + 保底 `min_keep` + 保守绝对下限**组合，避免一刀切。
- **P1-S4（2026-12-28）**：亲手编写离线消融脚本 `my_eval/eval_retrieval.py`（复用 `EvalCase` + `override_settings` 上下文管理器 + `bind_trace` 采集子 Span 耗时），基于 10 道覆盖黑话/跨语言/精确术语/高频词多噪声的真实片段级评测集跑出 4 组消融报告（`my_eval/eval_result/retrieval_result_2026-12-28_152848.md`）：`BM25`（Hit@5 `60%`, MRR@10 `0.323`, `13.5ms`）→ `Vector`（Hit@5 `50%`, MRR@10 `0.383`, `58.3ms`）→ `Hybrid+Glossary`（Hit@5 `90%`, MRR@10 `0.770`, `35.0ms`）→ `Hybrid+Glossary+Rerank`（Hit@5 `90%`, MRR@10 `0.900`, 9/9 召回题全中 Top-1, `10388ms` 其中 `rerank` 占 `97.8%`）。编码中排查修复了漏加 `@dataclass`、`k.lower` 漏括号、外层 `span` 被循环变量覆写、`expected_doc_ids` 误写成 `expected_chunk_ids` 导致全 `0%`、未截断 `[:10]` 导致 MRR@10 口径不一致及 Warmup 预热等典型坑。
  - **面试复盘**：准确抓住 `rerank` 占 97.8% 延迟并提出切换云端 GPU API 方案，简历 STAR 初稿核心量化数据完整；**需强化点**：① 区分检索层指标与端到端指标——多跳/多相关文档场景下 **`MRR@10` 的盲区是只看首个命中排名、完全忽略第 2/3 个必看片段是否召回**，工业界应改用 **Recall@K（多片段完整召回率）+ NDCG@K（位置折损 + 多级相关性）**；② 排查 Bad Case 不可仅凭 Top-10 结果推测，因粗排送入 Reranker 的是 Top-20，必须**逐级打点漏斗排查**（Query 扩展词 → BM25/Vector Top-40 → RRF Top-20 → Rerank 原始分与截断长度）；③ 延迟优化除换 GPU API 外，还要配合**算法/系统层组合拳**（按 `O(N·L²)` 缩减 `rerank_top_n` / `rerank_max_chars`、置信度门控自适应跳重排、双路检索并行、高频缓存）；④ **严防简历致命拼写错误**：是 **`MRR@10`**（Mean Reciprocal Rank），千万不要写成 `MMR@10`（Maximal Marginal Relevance）。
- **P2-S1（2026-12-29）**：完成 `SYSTEM_PROMPT`、`ToolDispatcher`、`_finalize`、`projection.py` 与 `apply_usage` 5 处前缀稳定性审计，修复 `dispatcher.py` 按工具名排序锁死确定性、`trace.py` 补充 `prompt_cache_hit_tokens` 兜底；亲手编写多轮缓存评测脚本 `my_eval/eval_cache.py` 跑通 4 轮连续追问，实测整体缓存命中率 **`85.5%` → `87.7%`**（T4-S2 单步达 **`99.2%`**，精确印证 64-token 块级前缀对齐），4 轮总成本从 `¥0.2083` 降至 `¥0.0562`（**节省 `73.0%`**），并主动区分了 `User TTFT (21.8s)` 与 `LLM Span TTFT (3.7s)`。编码中排查修复了 `user_ttf_ms` 双条件反转、`except` 返回类型不匹配、对 `dict` span 误用 `getattr`、`list.sort` 漏 `key=`、节省率分母误用现价、字符串列表漏逗号隐式拼接等典型坑。
  - **面试复盘**：准确用业务直觉讲清前缀因果依赖、结合自身代码举出 3 类真实 Cache 失效点（工具顺序、收口去 tools、滑窗丢头），并能用实测数据估算每轮改旧消息的缓存损失；**需强化点**：① 底层原理用 **Causal Self-Attention（单向因果注意力）+ 位置编码（RoPE）** 精准表述——第 $k$ 位改动会导致其后所有层 $K/V$ 张量整体漂移，无法片段式复用；② 动态内容排布要区分 **三层缓存层级**：`L1 全局静态（tools + 通用 system，跨用户共享）→ L2 会话静态（用户画像放 system 末尾或首条消息，避免破坏 L1 跨用户共享）→ L3 轮次动态（历史/检索结果/时间 Append-only 放末尾，时间可按需截断到日期粒度）`；③ 明确“省 Token vs 保 Cache”的账本与工业界 **高水位批量折叠（Watermark Compaction）** 策略——缓存价仅 1/50 时，每轮微调折叠导致的全量 Miss 反而更贵，平时应严格 Append-only，触碰高水位再一次性批量压缩。
- **P2-S2（2026-12-30）**：在 `backend/conversation/projection.py` 实现按引用价值分级的历史 `ToolMessage` 单行存根折叠（正则提取 `[doc_id#seq]` / `[boss_db:...]` 集合求交集防前缀误匹配、`model_copy` 保障原始 transcript 不可变、`sorted()` 锁死存根确定性、折叠置于 `fits()` 预算判定前），透传 `config.py`/`manager.py` 配置开关，并编写离线单测 `tests/test_projection_folding.py`（5/5 全绿）。编码中排查修复了 `list & set` `TypeError`、`and`/`or` 判定写反、闭包漏传 `policy`、`fold_old_tool_messages` 开关漏判及单测参数解包等典型坑。
  - **面试复盘**：准确对比 Observation Masking（保链路、无损引用、零额外摘要开销）与 LLM 摘要压缩（有损失真风险 + 额外成本）并给出阈值分层触发思路；第 2 题提出的 **“投影层记录激活文档 + 后置引用核验 + 从不可变原始 transcript 按需解冻（Unfold）重答”** 极具架构亮点；**需强化点**：① 分层触发结合 Prompt Cache 细化为 **三层水位**：`L0 Append-only（<50% 吃满缓存）→ L1 批量 Observation Masking（50%~70% 零成本卸冗余）→ L2 结构化模板 LLM Compaction（>75% 按固定槽位压缩防丢数值）`；② 防幻觉除拦截“假引用”外，还需防“**不标引用的静默偷跑**”（存根只留元数据不留半截正文 + 提供 `O(1)` 按 `chunk_id`/`tool_call_id` 展开原文的轻量工具 + 数值出处校验），且系统层解冻重答必须设 `1~2` 次最大重试熔断防死循环。
- **P2-S3（2026-12-31｜Phase 2 收官）**：亲手编写 `my_eval/eval_folding.py` 跑通 7 轮主题漂移长对话 `theme-drift` 与 5 轮反例 `fold_keep_recent_groups` 的 `fold=False` vs `fold=True` 量化 A/B 压测（报告 `my_eval/eval_result/folding_result_2026-12-31_145425.md`）：实测 `theme-drift` 总 Input 降 `18.1%`（`663k → 543k`），但 Uncached Input 反涨 `+13.5%`（`45.2k → 51.3k`），T3–T7 折叠生效后轮轮成本反涨 `+2.8% ~ +22.2%` 且工具重查增加；反例 T4 抓到 Fold 组漏答 `Immortal Flame`、`Erda Nova` 绑定推迟与 `诅咒第3层` 且证据边界放松。编码中排查修复了 `dataclasses.replace` 漏接返回值、`"KIND_TOOL"` 字符串字面量、`ZeroDivisionError` 除零、Δ 方向与格式错位、漏 `lines.append`、Markdown 表格塞多行长文本撑炸等典型坑。
  - **面试复盘**：准确抓住“总 Input 降但 Uncached 涨”与“工具调用次数上升”两个核心线上预警信号，并记住存根文本确定性要求；**需强化点**：① 区分“**多层策略（存根 vs 摘要）**”与“**同一层内部的高低双水位滞回（Hysteresis，如 70% 触发一次性批量压回 40%）**”——单阈值压回 49% 会导致每轮抖动（Thrashing）持续击穿缓存；② 保缓存不能只靠存根文本确定性，核心是要在 Session 状态里**持久化折叠水位线（`compaction_cursor`）**，两次批量折叠之间严禁新增折叠，确保前缀严格 Append-only；③ 线上监控补充**重复工具调用率（Re-fetch Rate）、无引用断言率与用户纠正率**；离线控制变量评测严禁靠“把文档缩短成单 chunk”（会破坏真实长上下文压力），工业界标配是 **Frozen Prefix Replay（冻结同一份 T1–T3 历史 transcript，仅对 T4 做 `fold=False/True` 严格单变量回放）+ `temperature=0` 多次均值 + 事实清单召回核验**。
