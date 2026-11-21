# 007 — 分词粒度 + 标题加权落地（W3 定版）

| 项 | 值 |
|---|---|
| 时间 | 2026-11-18 ~ 2026-11-21 |
| 用例集 | 74 条 / 80 轮（`cases_hash = 649e4c3d8b863864`，与 002~006 相同） |
| 开工前基线 | `run_dir/4d53ba91`（64/80，`code_hash=f7c11506341d9336`，`prompt_hash=96bdd418ef7e4509`） |
| **本次 run** | **`run_dir/3f6c894c`**（68/80，`code_hash=7800cffb2579c4da`，`prompt_hash=96bdd418ef7e4509`） |
| 离线前置 | 005（bigram A/B）、006（heading A/B + α 扫描），均 $0 |
| 结论 | **达成**：全量 **64/80 → 68/80（85%）**；`ctx` **0.80 → 0.90**、`doc` 0.94 → 0.96、`contain` 0.81 → 0.85；工具/轮 3.55 → **3.38**，工具字符/轮 19,729 → **18,524**。四项指标同时变好且更省 |

---

## 0. 一句话摘要

把 005/006 在 bench 里验证过的两刀一起落进 backend：**`tokenize` 改成单字 + 相邻双字**、
**片段排序加标题路径加权（α=3）**。全量通过率 80% → 85%，`ctx_recall` +0.10，
同时工具调用与字符消耗都下降。

---

## 1. 目标与判据

W3 的目标来自 004 §9 的遗留 1（A 组 7 轮 `ctx=0`）与 005 §6（A@k 不动）。

| 判据 | 阈值 | 结果 |
|---|---|---|
| 全量通过率 | ≥64/80（不低于 W2 定版） | **68/80** ✅ |
| `ctx_recall` | ≥0.80 | **0.90** ✅ |
| `doc_recall` | 不降（0.94） | **0.96** ✅ |
| `contain` | 不降（0.81） | **0.85** ✅ |
| `multi_hop` | 保持 10/10 | **10/10** ✅ |
| 成本 | 不明显上升 | 工具/轮 ↓0.17，字符/轮 ↓1,205 ✅ |

---

## 2. 改动清单

### 2.1 backend（由项目作者实现）

| 文件 | 变化 |
|---|---|
| `backend/knowledge/retrieval.py` | `tokenize` 改为**单字 + 相邻双字**（CJK 连续片段内生成 bigram；ASCII 仍整词；保留单字兜底） |
| 同上 | 新增 `_CHUNK_HEADING_TOKENS`：建索引时随 `_CHUNKS` 一起算，`chunk_id → heading_path 词元集合` |
| 同上 | 新增 `_rank_chunks(q_tokens)`：`BM25 × (1 + α × 标题命中率)`，重排后返回；`retrieve_chunks` / `retrieve_chunks_in_doc` / `search_chunks` 三处统一走它 |
| `backend/config.py` | `heading_alpha: float = 3.0` |
| `eval/record.py` | `heading_alpha` 进 `SNAPSHOT_SETTINGS` |

实现时修掉的两处崩溃（首版 `_rank_chunks` 每次调用必抛）：

1. `q_set & _CHUNK_HEADING_TOKENS.get(cid, [])` —— `set & list` 且结果未取 `len`；
2. `sorted(..., key=lambda kv: (-kv[1], kv[0]))` —— `kv[1]` 是元组，不能取负。

> 教训：`smoke_orchestrator.py` 用假工具，抓不到这类错；**改检索后先手动跑一次
> `retrieve_chunks_in_doc` 再录全量**。

### 2.2 eval（基准侧）

| 文件 | 变化 |
|---|---|
| `eval/bench_core.py` | 新增 `in_doc`（固定 top-1 文档的篇内排序，生产 `retrieval_in_document` 的形态）、`_global_heading`、`_in_doc`、`_heading_sets`、`_boost`；`make_retrievers(..., heading_alphas=)` |
| 同上 | `RetrieverSpec.tokenizer` 改为**按语义探测**（探针 `"强化核心"`），不再写死 `cjk_char` |
| `eval/retrieval_bench.py` | `--heading-alpha`（可重复，做 α 扫描）、`--retriever-a/-b`；新增 `--mode parity`；产物记录 `params.heading_alphas` 与逐检索器 `tokenizer` |

### 2.3 对照装置修复（006 §5 遗留）

backend 加了加权之后，`backend_search` 与 `chunk_global` 的旧对照**自动失效**。
新增 `--mode parity`：参考对象跟着后台配置走（`A=backend_search`，
`B=chunk_global_heading_a<settings.heading_alpha>`），比"文档顺序 + 每篇首片段"。

---

## 3. 离线预测 vs 实测

| 来源 | 预测 | 实测 |
|---|---|---|
| 005 | bigram：`R@1` +0.11、`MRR` +0.11、`A@k` +0.01 | 定位变准、取数不变 → 与预期一致 |
| 006 | heading α=3：`in_doc` `A@5` 0.61 → 0.72（+11pp） | 全量 `ctx` 0.80 → **0.90**（+10pp） ✅ |
| 006 §5 | 锚点 35% 字面在标题里，可能"按构造必然" | `contain` 也涨了（0.81→0.85），说明不是纯锚点拟合 |
| 006 §3.3 | `system` 的 `R@1` 可能掉 | 未掉：system 9/11 → **10/11**，`ctx` 0.82 → 0.91 |

---

## 4. 结果

### 4.1 总表（三轮）

| 指标 | `c5c44bed`（W2 前） | `4d53ba91`（W2 定版） | **`3f6c894c`** |
|---|---|---|---|
| 通过率 | 64/80 (80%) | 64/80 (80%) | **68/80 (85%)** |
| doc_recall | 0.95 | 0.94 | **0.96** |
| ctx_recall | 0.86 | 0.80 | **0.90** |
| contain | 0.82 | 0.81 | **0.85** |
| 工具/轮 | 4.01 | 3.55 | **3.38** |
| 工具字符/轮 | 15,196 | 19,729 | **18,524** |

工具构成（270 次）：`search_knowledge` 125、`retrieval_in_document` 112、
`read_knowledge_catalog` 21、`read_knowledge_sub_catalog` 10、`retrieval_among_document` 2。
收口：`no_tool_calls` 77 / `no_progress` 2 / `chars_exhausted` 1。

### 4.2 分类别

| category | n | 通过（W2→新） | doc | ctx |
|---|---|---|---|---|
| alias_typo | 6 | 6/6 → **5/6** | 1.00→1.00 | 1.00→**0.83** |
| ambiguous | 2 | 1/2 → 1/2 | 1.00→1.00 | 0.50→**1.00** |
| boss | 4 | 3/4 → **4/4** | 1.00→1.00 | 1.00→1.00 |
| job_skill | 24 | 21/24 → **23/24** | 1.00→1.00 | 0.88→**1.00** |
| multi_hop | 10 | 10/10 → 10/10 | 1.00→1.00 | 1.00→1.00 |
| multi_turn | 12 | 6/12 → **8/12** | 0.75→0.83 | 0.50→**0.67** |
| negative | 9 | 7/9 → **6/9** | — | — |
| patch_note | 2 | 1/2 → 1/2 | 1.00→1.00 | 0.00→**0.50** |
| system | 11 | 9/11 → **10/11** | 0.91→0.91 | 0.82→**0.91** |

### 4.3 逐轮翻转（6 上 / 2 下）

**变好**：`system-damage-final`、`job-mechanic-hexa`、`boss-seren-phase`、
`job-pathfinder-boost`、`multi-kinesis-numeric:t0`、`multi-flame-scissors:t1`
（覆盖 A / B1 / B2 / C 四类病因）。

**变差**：`alias-ilmage-01`、`neg-out-of-scope-crawler-01` —— 见 §5。

---

## 5. 两个回归：一条是真 bug，一条是断言

### 5.1 `alias-ilmage-01`：doc_id 被抄成了"id（标题）"

```
retrieval_in_document(
  doc_id = "skill_arch-mage-ice-lightning-（冰雷魔导师 Arch Mage (Ice, Lightning) 技能数据）"
)  → 0 段 → ctx=0 → 答"未能取到该章节"
```

正确 id 是 `skill_arch-mage-ice-lightning-`。模型把片段头里的
**`文档：{doc_id}（{title}）`** 整段抄走了。

这是 004 引入 `with_doc_id=True` 时的**格式缺陷**：id 与标题之间只有一个中文括号，
而被抄的这篇 id 本身以 `-` 结尾，边界不可辨。**潜伏了两轮，这次刚好踩中。**

修法（backend）：把片段头改成可解析的形式，例如
`【片段 1/n｜doc_id=skill_x｜文档：标题｜章节：…】`；并让 `retrieval_in_document`
在收到不存在的 `doc_id` 时返回**相近候选**，而不是一句"未能找到文档片段"。

### 5.2 `neg-out-of-scope-crawler-01`：拒答正确，断言不认

答案："抱歉，这个问题**不在**我能回答的范围内……"
而 `must_contain_any` 要求出现 `没有 / 未收录 / 不包含 / 无法 / 不知道 / 未涵盖 / 没有相关` **之一**。

**行为正确、断言过窄。** `neg-out-of-scope-game-01` 同型。修法是给 `must_contain_any` 补
"不在 / 范围"，但这会改 `cases_hash`，需单独一次 run。

---

## 6. 失败归因（12 轮）

| 组 | 轮数 | 明细 |
|---|---|---|
| **A. doc 对、ctx=0** | **4** | `multi-archmage-compare:t0`、`multi-starforce-protect:t1`、`patch-271-collab`、`alias-ilmage` |
| **B1. 证据在、答案改写** | **3** | `ambig-archmage-both`、`job-ark-boost`、`multi-starforce-protect:t0` |
| C. 第 2 轮不检索 | 1 | `multi-kinesis-numeric:t1` |
| D. 负样本 | 3 | crawler / game（断言，见 §5.2）、debug（确实写了代码） |
| E. 文档没定位到 | 1 | `system-upgrade-protect`（`doc=0.0`，4 次调用均未命中） |

对比 004 时的分布（A 7 / B1 3 / B2 2 / C 2 / D 2）：**A 7→4，B2 清零，C 2→1。**

### A 组（W3-b 的靶子）回访

| 状态 | 轮 |
|---|---|
| ✅ 修好 | `system-damage-final`、`job-mechanic-hexa` |
| ⚠️ ctx 0→1.0，但仍 contain 不合格 | `ambig-archmage-both`、`multi-starforce-protect:t0` |
| ❌ 仍是 ctx=0 | `multi-archmage-compare:t0`、`multi-starforce-protect:t1`、`patch-271-collab` |

**7 轮里 2 轮完全修好、2 轮证据到位但答案没写、3 轮未动。** 标题加权解决的是"篇内排序"，
对"模型没把证据写进答案"（B1）和"文档没定位到"（E）无能为力。

---

## 7. 量具状态

```powershell
# 对**新基线**回放：生产代码能逐位重现当时的检索
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run run_dir/3f6c894c
# → 工具调用 270 次，可重放 269（检索 239 / 目录 30），跳过失败 1
# → 检索类逐位一致 239/239 ✅   目录类字符数一致 30/30 ✅

# 生产函数 vs bench 变体（参考对象随配置自动切换）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode parity --input p1
# → 请求 71 条 | 文档顺序不一致 0 | 每篇首片段不一致 0
```

对**旧基线** `c5c44bed` 的 replay 现在是 26/149——这是预期的（排序变了），
新基线已换成 `3f6c894c`。

---

## 8. 验收清单

| # | 判据 | 结论 |
|---|---|---|
| 1 | 全量 ≥64/80 | ✅ 68/80 |
| 2 | `ctx` ≥0.80 | ✅ 0.90 |
| 3 | `doc` 不降 | ✅ 0.96 |
| 4 | `contain` 不降 | ✅ 0.85 |
| 5 | `multi_hop` 10/10 | ✅ |
| 6 | 成本不明显上升 | ✅ 工具/轮 ↓、字符/轮 ↓ |
| 7 | 新基线可回放 | ✅ 239/239 |
| 8 | 搬运校验 | ✅ parity 71/71 |
| 9 | 离线回归网 | ✅ `smoke_orchestrator.py` 18/18 |

**判定：达成。**

---

## 9. 遗留

| # | 事项 | 归入 |
|---|---|---|
| 1 | 片段头 `doc_id（title）` 边界歧义 → 抄错 id | **W3 收尾（优先）** |
| 2 | 未知 `doc_id` 应返回候选，而不是"未找到" | W3 收尾 / W4 |
| 3 | 负样本 `must_contain_any` 词表过窄（2 轮假失败） | 断言复核（需改 `cases_hash`） |
| 4 | A 组剩 3 轮 `ctx=0` | W3-c（RRF / 融合）或 W4 |
| 5 | B1 3 轮"证据在、答案改写" | 断言复核 + 答案规范 |
| 6 | C 组 1 轮（第 2 轮不检索） | W6 跨轮证据 |
| 7 | E 组 1 轮（`system-upgrade-protect` doc=0） | 单独复现 |
| 8 | 数值类问题仍靠 LLM 读文本心算 | **W4** |
| 9 | 答案无数值引用、无法机械核验 | **W5** |
| 10 | `output` 预算仍按片段正文卡（渲染后可能超） | W6 |

---

## 10. 如何复现

```powershell
# 全量（约 $2 / 20 分钟）
.\.venv\Scripts\python.exe -m eval.runner

# 新基线回放 / 搬运校验
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run run_dir/3f6c894c
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode parity --input p1

# 离线复算 α 曲线（与 006 同一套）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p1 `
    --heading-alpha 1 --heading-alpha 3 `
    --retriever in_doc --retriever in_doc_heading_a1 --retriever in_doc_heading_a3 `
    --out-dir eval/bench/w3b
```

---

## 11. 版本链

| run | prompt_hash | code_hash | 说明 |
|---|---|---|---|
| `c5c44bed` | `0b70f30b1fd71446` | `bb7c1899b194a243` | W2 前基线（64/80） |
| `4d53ba91` | `96bdd418ef7e4509` | `f7c11506341d9336` | W2 定版（64/80） |
| **`3f6c894c`** | **`96bdd418ef7e4509`** | **`7800cffb2579c4da`** | **W3 定版（68/80）** |
