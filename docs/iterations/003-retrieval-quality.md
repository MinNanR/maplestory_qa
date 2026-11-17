# 003 — 检索与数据质量（台阶 3）

| 项 | 值 |
|---|---|
| 时间 | 2026-10-14 ~ 2026-11-10（本轮只做 **W1 测量层**） |
| 用例集 | 74 条 / 80 轮（`cases_hash = 649e4c3d8b863864`，与 002 相同） |
| 开工前基线 | `run_dir/c5c44bed`（74 条 / 80 轮，`code_hash=bb7c1899b194a243`，`prompt_hash=0b70f30b1fd71446`） |
| 本次 run | **无录制**。W1 全离线：零 LLM、零网络、$0、秒级 |
| 离线产物 | `eval/bench/649e4c3d8b863864.probe.p1.json` / `.probe.p3.json`（生成命令见 §8） |
| 基准代码 | `code_hash = 219067f595d743b0`（`eval/bench_core.py` + `eval/retrieval_bench.py`） |
| 结论 | **W1 达成**：量具校准通过（回放 304/304、round-trip 71/71）；P1/P3 基线出炉；**W2（全局片段检索）判为 GO** —— 同一批二跳词下 `R@5` 0.50 → 0.90 |

---

## 0. 这一轮为什么只做测量

台阶 3 的题目是"检索与数据质量"，但改检索之前必须先能**看见检索**。002 §3.3 已经写明：

> `llm_model` 未固定 `temperature`，结果里 **< 3pp 的差视为噪声**。

而检索侧的改动大多落在这个区间（002 §3.2 那 7 个翻转轮就是证据）。在 20 分钟 / $2 的外循环上做检索实验，
等于扔硬币。所以本轮把"检索"这一个部件从端到端链路里摘出来，造一把**零成本、秒级、确定性**的尺子。

**本轮的验收标准是"跑完之后系统行为一点不变"** —— 只新增 `eval/` 下的代码，`backend/` 零改动
（`prompt_hash` 因此仍是 `0b70f30b1fd71446`）。

---

## 1. 量具的组成

```
eval/retrieval_bench.py   流程：CLI / 8 阶段编排 / 报告 / 产物 / --diff / 自检
eval/bench_core.py        零件：片段台账 / 回放抽取 / 4 个检索器 / 判定 / 聚合
eval/bench/probe.jsonl    手写检索输入（P3 二跳词），10 条
```

八阶段：加载考题 → 建片段台账 → 构造输入 → 跑检索 → 判定 → 聚合 → 输出 → 自检。

### 1.1 片段台账（`build_ledger`）

**独立重新分块**，不复用 `retrieval._CHUNKS`。原因不是洁癖：

> 如果台账直接读生产缓存，"回放校验"就变成同义反复 —— 两边永远相等，抓不到任何漂移。

| 项 | 值 |
|---|---|
| 文档 | 62（无正文 0） |
| 片段 | 5066 |
| 锚点 | 82 次出现 / 71 个唯一 |
| 锚点三级 | **OK 71 / STRADDLE 0 / UNREACHABLE 0** |
| 交叉校验 | `doc_chars` 62/62 逐文档一致 ✅ |
| 构建耗时 | 0.5 ~ 0.7 s |

两条可写进结论的事实：

1. **`STRADDLE` 为 0**。上一轮担心"锚点跨片段边界导致线上永红"，实测不存在 ——
   锚点长度（6~44 字符）都落在单片段内，用例集在这一维度是干净的。
2. **没有死文档**。`KNOWLEDGE_CATALOG` 62 篇全部有正文，`no_text = 0`。

### 1.2 回放闸门（P0）

用录制里**模型当时真实用过的参数**原样重跑一遍检索，逐位比对。

对 `run_dir/c5c44bed`：

```
工具调用 321 次 → 可重放 304（检索 149 / 目录 155）
跳过：去重 17 / 失败 0 / 其他 0
检索类逐位一致 149/149 ✅    目录类字符数一致 155/155 ✅
```

三个必须踩对的点（都已固化在代码里）：

- **去重调用必须跳过**：去重发生在 `ToolExecutor`（`execution.py:48`），不在 `dispatcher`；
  硬重放会拿到真实输出，而录制里是 109 字的提示串。
- **走 `dispatcher.dispatch()`**，不直接调检索函数：工具层是 `(doc_id, retrieval_texts)`，
  检索层是 `(queries, doc_id)`，参数顺序相反。
- **`max_chars` 不在工具 schema 里**（`dispatcher` 按 `properties` 过滤），模型传不进来，
  永远取默认 6000 → 重放是确定性的。

顺带发现 1 次"检索返回空片段"：

```
job-khali-sharedhexa:t0  retrieval_in_document  doc_id='skill_kali'
  相近的真实 id：['skill_khali', 'skill_kain', 'skill_kaiser']
```

模型编了一个不存在的 `doc_id`（真实是 `skill_khali`），工具返回 8 个字的"未能找到文档片段"，
没有任何线索。这条是 W2 顺带要改的小事：**错误应该是观察，不是死胡同**。

### 1.3 判定与自检

`judge_turn` 的口径与 `eval/metrics.judge` 逐条对齐（`doc_recall` 只用 `expect_doc_ids`、
分母是锚点数、锚点逐片段匹配、`None` 不等于 0）。自检 5 项：

```
ledger_invariants PASS  docs=62 chunks=5066 anchors_ok=71 straddle=0 unreachable=0
replay            PASS  检索 149/149，目录 155/155，跳过去重 17
determinism       PASS  3 个检索器 × 80 条请求，两遍结果一致
known_failures    PASS  整句 rank=miss / 'Shadow Rain' rank=1（两条已知失败）
roundtrip         PASS  71 轮与 eval.metrics.judge 逐位相等
```

`roundtrip` 是这一节最重要的一行：它证明 bench 和 `metrics` 是同一把尺子。

**被显式跳过的 9 轮**（进报告 `skip` 列，不静默丢）：

| 原因 | 轮数 | 说明 |
|---|---|---|
| `no_retrieval` | 4 | `expect_no_retrieval=True`，考的是"不该调工具" |
| `no_expect` | 5 | 只有 `must_contain` / `must_not_contain`，没有检索侧断言 |

### 1.4 搬运校验：bench 原型 → backend 实现（W2 的预备）

W2 的检索函数先在 bench 里以 `chunk_global` 的身份存在，再搬进
`backend/knowledge/retrieval.py` 成为 `search_chunks`。为了把"搬错了"和"策略不一样"分开，
bench 里加了一个 `backend_search` 检索器，直接调用**生产函数**，与原型逐条对照。

| 项 | 结果 |
|---|---|
| 请求数 | 81（P1 71 + P3 10） |
| 文档顺序 | **81/81 完全一致** ✅ |
| 每篇首个片段 | 80/81 一致；1 条不同，经查是**分数并列**（`skill_dual-blade#13` 与 `#6` 均为 7.283687766），只差 tie-break：全局按 `chunk_id`、篇内按 `seq` |

**结论：搬运正确。** 剩下的差异全部来自归并策略，不是实现错误。

由此要记住两个检索器的分工：

| 检索器 | 形态 | 用途 |
|---|---|---|
| `chunk_global` | 纯 top-k 片段 | 天花板 / W2 的定价依据 |
| `backend_search` | 每篇 1 段、不限文档数 | **搬运校验**专用，不是工具最终形态 |

把 `backend_search` 当成 W2 的验收基线会误导：它按文档归并，`R@5` 0.83 → 0.89（覆盖更多文档），
但 `A@5` 0.57 → 0.38（每篇只剩一段，锚点更容易漏）。**工具最终取 `top_n_docs` 与 `per_doc` 多少，
要在 bench 里用同一套指标定**，而不是照搬校验用的参数。

---

## 2. 输入路径：P1 与 P3

线上真正传给检索工具的词，是模型**临场生成的**（P0），不在 case 里。所以离线要分两种问法：

| 代号 | 输入 | 来源 | 测什么 |
|---|---|---|---|
| P0 | 模型真实用过的参数 | `run_dir` 录制 | 量具校准（不可作为检索能力基线：它固定了模型当时选的那篇文档） |
| **P1** | 用户原句 | `case.turns[].query` | **下界**：自然语言直查 |
| **P3** | 二跳检索词 | `eval/bench/probe.jsonl`（手写） | 二跳可达性：给对名字，能不能反查到那篇文档 |

**P2（全轮手写探针，71 条）本轮未写** —— 它不是 W2 决策的必要条件，见 §6。

---

## 3. 基线：P1（用户原句，71 可判轮）

### 3.1 `chunk_global`（全库 5066 片段 BM25，W2 的原型）

| category | n | R@1 | R@3 | R@5 | R@10 | R@20 | R@24 | MRR | A@5 | A@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| alias_typo | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 0.83 |
| ambiguous | 2 | 0.00 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 0.33 | 0.50 | 1.00 |
| boss | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| job_skill | 24 | 0.75 | 0.83 | 0.83 | 1.00 | 1.00 | 1.00 | 0.81 | 0.67 | 0.83 |
| **multi_hop** | 10 | 0.27 | 0.50 | **0.50** | 0.50 | 0.50 | 0.50 | 0.75 | 0.47 | 0.47 |
| multi_turn | 12 | 0.67 | 0.71 | 0.75 | 0.75 | 0.75 | 0.75 | 0.78 | 0.42 | 0.75 |
| patch_note | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| system | 11 | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.94 | 0.64 | 0.91 |
| **OVERALL** | **71** | 0.72 | 0.81 | 0.83 | 0.89 | 0.89 | 0.89 | 0.84 | 0.57 | 0.80 |

名次分布（OVERALL）：`rank=1:55 / 2-3:10 / 4-10:6 / >10:0 / miss:16`

### 3.2 `two_stage_nav`（目录前 3 篇 → 篇内取片段，**现状路径的近似**）

| category | n | R@1 | R@3 | R@5 | R@10 | R@20 | R@24 | MRR | A@5 | A@20 |
|---|---|---|---|---|---|---|---|---|---|---|
| alias_typo | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.33 | 0.83 |
| ambiguous | 2 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| boss | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 0.50 |
| job_skill | 24 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.67 | 0.75 |
| **multi_hop** | 10 | 0.37 | 0.50 | **0.50** | 0.50 | 0.50 | 0.50 | 0.87 | 0.38 | 0.38 |
| multi_turn | 12 | 0.62 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 | 0.79 | 0.33 | 0.58 |
| patch_note | 2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| system | 11 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.73 | 0.73 |
| **OVERALL** | **71** | 0.82 | 0.89 | 0.89 | 0.89 | 0.89 | 0.89 | 0.94 | 0.50 | 0.67 |

名次分布（OVERALL）：`rank=1:64 / 2-3:7 / 4-10:0 / >10:0 / miss:16`

> `two_stage_nav` 含 `retrieve_chunks` 的「每篇至少一段」兜底（只看字符预算、不看分数），
> `anchor_hit` 会偏高；候选文档已压到 3 篇，否则会低估粗搜的收益。

---

## 4. 基线：P3（二跳检索词，10 轮）

`eval/bench/probe.jsonl`，每条一个第二跳该用的名字：

| case | 探针词 | `chunk_global` 名次 | `two_stage_nav` 名次 |
|---|---|---|---|
| `hop-blackmage-origin-bind-to-zero-01` | `Bind` | **miss（实测第 113/113）** | 1 |
| `hop-formulas-arcanepitch-to-luminous-01` | `Arcane Pitch` | 2 | miss |
| `hop-formulas-truesight-to-dawn-warrior-01` | `True Sight` | **1** | miss |
| `hop-kalos-heavensdoor-to-bishop-01` | `Heaven's Door` | **1** | 1 |
| `hop-patch-hexa-to-kinesis-01` | `Afterimage of the Otherworld` | **1** | miss |
| `hop-patch-shine-to-sia-erel-01` | `Tree of Stars` | 2 | miss |
| `hop-seren-holyfountain-to-bishop-01` | `Holy Fountain` | **5** | 1 |
| `hop-utility-attackspeed-to-bow-master-01` | `Quiver Cartridge` | 1 | 1 |
| `hop-utility-bind-to-zero-shadow-rain-01` | `Shadow Rain` | **1** | miss |
| `hop-utility-cdr-to-dawn-warrior-01` | `Blazing Assault` 等 3 个 | **1** | 1 |

| 检索器 | n | R@1 | R@3 | R@5 | R@24 | MRR | miss |
|---|---|---|---|---|---|---|---|
| `chunk_global` | 10 | 0.60 | 0.80 | **0.90** | 0.90 | 0.72 | **1** |
| `two_stage_nav` | 10 | 0.50 | 0.50 | **0.50** | 0.50 | 0.50 | **5** |

`chunk_global` 名次分布：`rank=1:6 / 2-3:2 / 4-10:1 / >10:0 / miss:1`

---

## 5. 结论（三条，都可确定）

### 结论 1：检索的瓶颈在**路径**，不在知识库

同一批二跳词，`chunk_global` 有 **9/10** 在 top-5 内，`two_stage_nav` 只有 **5/10**。
差异全部来自"第二跳文档进不了候选"：`retrieve_documents` 跑在 meta 的
`title / description / keyword / tags` 上，而**技能名不在那里**。

证据（同一个词，两个索引）：

```
skill_zero 的 meta keyword 里有 "Shadow Flash / Twin Blades of Time"，没有 "Shadow Rain"
retrieve_documents("Shadow Rain") → night-walker / shadower / bow-master / skill_zero(第 4)
chunk_global("Shadow Rain")       → skill_zero#104 第 1 名
```

所以 002 §4.4 的判断被证实：**多跳的 6 次调用里有一半是在为"目录里没有技能名"付代价。**

### 结论 2：输入质量与检索器能力各贡献一半，必须分开测

| 对比 | 指标（multi_hop） | A | B | Δ |
|---|---|---|---|---|
| 输入 P1 → P3（`chunk_global`） | R@5 | 0.50 | **0.90** | **+0.40** |
| 检索器 nav → chunk（P3） | R@5 | 0.50 | **0.90** | **+0.40** |

两个 +0.40 是同一件事的两面：**给对词**、**能反查**。只测 P1 会看到"两个检索器都是 0.50"，
从而错误地得出"全局检索没用"；只测 P3 会高估模型，因为它假设模型已经知道那个名字。
**两路都要有，这正是 P1 与 P3 并存的理由。**

### 结论 3：文档级"选对"与片段级"选对"是两件事

P1 全量对比里两者方向相反：

| 指标 | `two_stage_nav` | `chunk_global` | 说明 |
|---|---|---|---|
| R@1 | **0.82** | 0.72 | 目录索引吃 meta 关键词，中文职业名命中强 |
| A@5 | 0.50 | **0.57** | 但片段选择更差 |

如果只看 R@1，会认为现状已经很好；只看 A@5，会认为现状很差。**所以 W2 不是替换现状，
而是补一条"已知具体名字、不知道在哪篇"的路径。**

---

## 6. 已知问题与遗留

| # | 问题 | 影响 | 处置 |
|---|---|---|---|
| 1 | `hop-blackmage` 的探针 `Bind` 无区分度（第 113/113） | 该条被记成 miss | 单 token、IDF 低 + 长片段长度惩罚。换成第一跳文档里更具体的说法（如 `Origin`）可解；**本轮不改，不参与 W2 验收** |
| 2 | `hop-utility-attackspeed` 的 `Quiver Cartridge` 不在第一跳文档 `utility-related` 里 | fairness WARN；该条 `1.00` **不可信**（模型不可能知道这个词） | 本轮不改，**不参与 W2 验收** |
| 3 | 「二跳不可达」的判断需要修正 | 原本认为 `hop-kalos-heavensdoor` / `hop-seren-holyfountain` 查不到 | 实测 `chunk_global` 下分别是 **rank 1 / rank 5** —— 不可达的是**目录索引**，不是知识库。**不需要修数据** |
| 4 | ~~`doc_level` 的 `KeyError`~~ **已解决**（改用 `hit.doc_id`；`granularity == "doc"` 时 `anchor_hit` 置 `None`） | `doc_level` 现可用：P1 `R@1 0.82 / R@24 0.92`，`A@5/A@20` 正确显示 `--` | `rrf`（W3-c）可以接了 |
| 5 | P2（71 条手写探针）未写 | 无法量化"自然语言 vs 人工关键词"的全量差 | 非 W2 决策必需；等 W2 上线后再补 |
| 6 | 知识库内容错误：`Holy Fountain` 是否无视 80% 减疗 | 答案可能错，但检索指标看不出来 | 属数据质量，记入遗留；需回查 wiki 原文后单独修 |
| 7 | `001 §7` 的 `max_output_chars` 遗留条目已过期 | 代码里没有这个字段 | 真实问题是**渲染后超预算**：149 次检索里 41 次输出 > 名义 6000，最大 8090（`max_chars` 只约束片段正文，不含片段头）。到 W5/W6 一并处理 |

---

## 7. 下一步（不属于本轮）

| 工作包 | 内容 | 验收 |
|---|---|---|
| **W2** | 全局片段检索工具（`search_knowledge`）：`retrieval.py` 加全局查询 + 注册工具 + 改 system 的检索顺序 | 多跳工具/轮 6.00 → **≤4.0**；通过率 ≥80%；两条失败至少一条转 PASS |
| **W3** | 分词（CJK bigram）/ 标题加权 / RRF 融合；rerank 暂不做 | 以 W1 基准为准，逐项 Δ |
| **W4** | 技能数值离线解析 → `skills.jsonl` + `lookup_skill_data` | 数值题 `contain` 不降 |
| **W5** | 片段头带 `chunk_id` → 答案强制引用 → 机械数值核验 | 先量 `chars_count` 代价 |
| **W6** | `pool_retention` / `system` ctx 回归复现 / L1 的 K=2 实验 / 死代码清理 | 002 §7 既定 |

W2 的关键设计约束（来自本轮实测，不是推测）：

1. **chunk 级**，一次返回 `doc_id + 片段`（只返回 id 会让模型再调一次，收益减半）。
2. 工具 description 必须写清"**用具体的技能/系统名调用**"：整句查询下目标片段排 137/149，
   写错描述这个工具会看起来毫无效果。
3. 需要最低分阈值或"至少命中 2 个词元"：中文单字词元在全库 5066 片段上噪声很大。
4. 字符预算要按**渲染后的文本**算（见 §6 #7）。
5. `structured` 必须带 `chunk_ids`（评测口径）。

---

## 8. 如何复现

```powershell
# 量具自检（零成本）：期望 5 项 PASS
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode selfcheck --run run_dir/c5c44bed

# 回放闸门：期望 149/149 与 155/155
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run run_dir/c5c44bed

# P1 基线（71 可判轮）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p1 `
    --retriever chunk_global --retriever two_stage_nav --out-dir eval/bench

# P3 基线（10 轮二跳）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p3 `
    --probe eval/bench/probe.jsonl --retriever chunk_global --retriever two_stage_nav `
    --out-dir eval/bench

# 看清一次检索的排名与分数
.\.venv\Scripts\python.exe -m eval.retrieval_bench --show-scores hop-utility-bind-to-zero-shadow-rain-01

# 改前改后
.\.venv\Scripts\python.exe -m eval.retrieval_bench --diff eval/bench/A.json eval/bench/B.json
```

---

## 9. 两条纪律（写在这里，半年后还有用）

1. **离线不是线上。** 线上模型自己挑关键词、可多轮换词；离线只有一次检索。
   所以离线数字是**下界**，绝对值不可与线上比，只能比"同一批用例上的改前/改后"。
2. **先证明量具准，再信数字。** 任何一次 `judge_turn` 改动，都要重跑
   `--mode selfcheck`；`roundtrip` 一旦不 PASS，这一轮所有数字都作废。
