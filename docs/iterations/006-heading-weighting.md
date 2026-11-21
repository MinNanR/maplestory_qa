# 006 — 标题路径加权（W3-b）

| 项 | 值 |
|---|---|
| 时间 | 2026-11-21 |
| 用例集 | 74 条 / 80 轮（`cases_hash = 649e4c3d8b863864`，与 002~005 相同） |
| 本次 run | **无录制**。全部离线：零 LLM、$0、秒级 |
| 对照 | `in_doc`（固定 top-1 文档的篇内排序）vs `in_doc_heading_a{α}`；`chunk_global` 同族做全局对照 |
| code_hash | `c0b4da1a53421ece`（只改 `eval/`） |
| prompt_hash | `96bdd418ef7e4509`（未变，与 004 定版相同） |
| 结论 | **标题加权买"取数"**：篇内形态 `A@5` 0.61 → **0.72**（α=3）；与 bigram 可叠加，`R@1` 0.72→**0.85**、`MRR` 0.84→**0.96**、`A@5` 0.57→**0.69**；**上线前必须一次真实录制验证**（见 §5） |

---

## 0. 一句话摘要

005 证明 bigram 只解决"文档定位"（`A@k` +0.01）。本轮换一个信号：**片段所在的章节路径**。
`heading_path` 里写着"5 转技能 / Legacy Restoration"这类信息，而现在的 BM25 把它当普通正文算。
给标题命中加一个乘性加成后，**同一篇文档内的片段排序**明显变好——这正是 004 §7 A 组 7 轮（`doc=1.0` 但 `ctx=0.0`）所处的层次。

---

## 1. 假设与判据

> **假设**：A 组的病不在"文档选错"，而在"篇内片段排序"。
> 技能名几乎都出现在 `### 技能名` 这样的标题行上，而标题行同时写进了片段的 `heading_path` 与正文前缀。
> 如果把"查询词命中了章节路径"当作额外的相关性信号，锚点所在片段会更靠前。

判据（同样事先写死）：

| 判据 | 阈值 | 结果 |
|---|---|---|
| `in_doc` 的 `A@5`（生产形态） | **≥ +5pp** | **+11pp**（0.61→0.72） ✅ |
| `in_doc` 的 `A@20` | 不降 | 0.64→**0.73** ✅ |
| 全局 `R@1` / `MRR` | 不降 | 0.72→0.84 / 0.84→0.95 ✅ |
| P3（二跳）`R@5` | 保持 0.90 | 0.90 ✅ |
| `multi_turn` 的 `A@5` | 不继续下滑（005 里 0.42→0.33） | 0.42→**0.50** ✅ |

---

## 2. 器械

### 2.1 `in_doc`：这次实验的对照

bench 之前没有"篇内排序"的检索器——`two_stage_nav` 是"多篇 + 每篇至少一段"，`chunk_global` 是"全库 top-k"。
两者都混了"文档怎么分配预算"和"篇内怎么排序"。

`in_doc` 把变量按住：

```
doc_level top-1  →  只在这一篇里按分数取 top-6（受 max_chars 预算）  →  与生产 retrieval_in_document 同形
```

它的 `R@k` 恒等于"top-1 文档选对了没有"（0.82），所以这一组的差异只可能来自**篇内排序**。

### 2.2 加权公式：乘性，不用加性

```
heading_ratio = |查询词元 ∩ 该片段 heading_path 词元| / |查询词元|
score'        = bm25_score × (1 + α × heading_ratio)
```

为什么乘性：BM25 分数跨查询差一个量级（5~150），加一个 0~1 的常数等于没加。
`α=3` 表示"标题全中最多 4 倍"，听起来大，但只在 `heading_ratio` 接近 1 时生效。

### 2.3 三个变体，一次 run

| 变体 | 作用 |
|---|---|
| `in_doc_heading_a{α}` | 生产形态 + 加权（主实验） |
| `chunk_global_heading_a{α}` | 全局 + 加权（看是否顺带改善定位） |
| `chunk_global_bi_heading_a{α}` | **bigram + 加权**（两刀能否叠加，最终进 backend 的候选） |

`--heading-alpha` 可重复传，一次 run 出多档 α。

---

## 3. 结果

### 3.1 生产形态：`in_doc` 的 α 曲线（P1 71 轮）

| α | A@5 | A@20 |
|---|---|---|
| 0（对照） | 0.61 | 0.64 |
| 0.5 | 0.64 | 0.67 |
| 1 | 0.64 | 0.71 |
| 2 | 0.68 | 0.71 |
| **3** | **0.72** | **0.73** |
| 4 | 0.72 | 0.73 |

**拐点在 α=3**，之后饱和。`A@5` 净增 11pp，而 bigram 在同一指标上只有 +0.01。

### 3.2 全局形态（P1）

| 配置 | R@1 | R@3 | R@5 | R@24 | MRR | A@5 | A@20 |
|---|---|---|---|---|---|---|---|
| 单字（基线） | 0.72 | 0.81 | 0.83 | 0.89 | 0.84 | 0.57 | 0.80 |
| + bigram（005） | 0.83 | 0.89 | 0.89 | 0.89 | 0.95 | 0.58 | 0.81 |
| + heading α2 | 0.84 | 0.86 | 0.87 | 0.89 | 0.95 | 0.69 | 0.83 |
| + heading α3 | 0.84 | 0.86 | 0.87 | 0.89 | 0.95 | 0.70 | 0.83 |
| **bigram + heading α3** | **0.84** | 0.87 | 0.89 | 0.89 | 0.95 | **0.69** | 0.83 |
| bigram + heading α2 | 0.85 | 0.89 | 0.89 | 0.89 | **0.96** | 0.69 | 0.83 |

两刀的分工很清楚：**定位看 bigram（R@1/MRR），取数看 heading（A@5）**，且基本可叠加。

名次分布（期望文档）：`rank=1` 55 → 65（bigram）→ 66（bigram+heading）；
`miss` 始终是 16——**加权没有让任何原本取不到的文档变得可取**，只改变顺序。

### 3.3 按类别（P1，R@1 / A@5）

| category | n | 基线 | + bigram | **bigram + heading α3** |
|---|---|---|---|---|
| alias_typo | 6 | 1.00 / 0.50 | 1.00 / 0.33 | 1.00 / **0.67** |
| ambiguous | 2 | 0.00 / 0.50 | 0.50 / 0.50 | 0.50 / 0.50 |
| boss | 4 | 1.00 / 0.50 | 1.00 / 0.50 | 1.00 / **0.75** |
| job_skill | 24 | 0.75 / 0.67 | 1.00 / 0.71 | 1.00 / **0.83** |
| multi_hop | 10 | 0.27 / 0.47 | 0.42 / 0.52 | **0.47** / 0.52 |
| **multi_turn** | 12 | 0.67 / 0.42 | 0.62 / 0.33 | **0.71 / 0.50** |
| patch_note | 2 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| system | 11 | 0.91 / 0.64 | 0.91 / 0.73 | **0.82** / 0.73 |
| **OVERALL** | **71** | 0.72 / 0.57 | 0.83 / 0.58 | **0.84 / 0.69** |

两点值得记：

1. **bigram 在 `alias_typo` 与 `multi_turn` 上是负收益**（A@5 0.50→0.33、0.42→0.33），heading 把它们都救了回来（0.67、0.50）。
   原因是标题命中是**语义信号**（这段在讲 X），比字面双字更稳；
2. **`system` 的 R@1 掉了一格**（0.91→0.82）：标题加权会把"章节名相同但内容不同"的片段往前推。
   `A@5` 没掉（0.73），所以这是排序口味问题，不是能力退化——但要在录制里盯一眼。

### 3.4 P3（二跳 10 轮）

| 配置 | R@1 | R@5 | MRR |
|---|---|---|---|
| 单字 | 0.60 | 0.90 | 0.72 |
| bigram | 0.70 | 0.90 | 0.77 |
| bigram + heading α3 | 0.70 | 0.90 | 0.77 |

**与 bigram 完全相同**——标题加权对二跳没有副作用，也没有额外收益（P3 的瓶颈是文档选择，不是篇内排序）。

---

## 4. 机制

**为什么 `A@k` 涨而 `R@k` 不掉。**
加权只重排**已经能检索到的片段**，不改变召回集合（`miss` 恒为 16）。所以 `R@24` 不动，而 top-k 内的顺序变好。
这也意味着：**它修不了"文档根本没被检索到"的那类失败**。

**为什么 α 到 3 就饱和。**
`heading_ratio` 是 0~1 的有界信号。α 大到一定程度，凡是"标题命中"的片段都已经被推到最前，
再加权重只是在调整它们之间的顺序——而它们往往已经排在最前。α=3 是"够用"的位置，不是最优点。

**为什么它和 bigram 是互补的。**
bigram 改的是**词元**（同一个词怎么被看见），heading 改的是**字段**（这个片段属于哪个章节）。
前者影响全库检索的召回与排序，后者只影响已有候选的顺序。所以一个涨 `R@1`，一个涨 `A@5`。

---

## 5. 一个必须写下来的保留意见

我量了锚点的构成：**71 个锚点里只有 25 个（35%）字面出现在 `heading_path` 里**。

- 这 35% 的收益**可能是"按构造必然"**：锚点由 `gen_cases` 从章节正文（含标题行）摘出，
  标题加权天然更容易命中它们；
- 其余 65% 的收益来自"章节主题匹配"——查询里的技能名与该片段所在章节同名，是真实的相关性信号；
- 但 `A@k` 终究是**锚点指标**，不是答案质量。

**结论：这 11pp 不能当作"答案会变好 11pp"来读。上线前必须用一次真实录制确认
`contain` / 通过率没有反向变化。**

另一条 bench 覆盖不到的事：本轮所有测量里，**文档选择仍走旧的单字 `_DOC_INDEX`**。
一旦 backend 的 `tokenize` 换成单字+bigram，文档级索引也会变，`doc_recall` 的预测值会失真。
这也是"必须录一次"的原因之一。

---

## 6. 决定与交接规格

**推荐配置**：`tokenize` = 单字 + 相邻双字；篇内/全局排序都加 `α=3` 的标题加权。

以下由 backend 实现（本轮不改 `backend/`）：

### 6.1 分词

把 `backend/knowledge/retrieval.py` 的 `tokenize` 改成"单字 + 相邻双字 + ASCII 整词"，
语义与 `eval/bench_core.py` 的 `_tokenize_uni_bi` 一致：

- CJK 连续片段内：每个字一个词元，再加每对相邻两字；
- 非 CJK：连续字母数字为一个词元；
- 保留单字是兜底（纯 bigram 会让"只命中一个字"的查询彻底落空）。

### 6.2 标题加权

```
heading_tokens[chunk_id] = set(tokenize(chunk.heading_path or ""))     # 建索引时算一次
heading_ratio            = |set(q_tokens) ∩ heading_tokens[chunk_id]| / |set(q_tokens)|
score'                   = bm25_score × (1 + α × heading_ratio)       # α = 3
```

实现要点：

| 点 | 说明 |
|---|---|
| 计算时机 | `_ensure_indexes` 里随 `_CHUNKS` 一起建，避免每次查询重算 |
| 空标题 | `heading_path` 为空（根节点片段）→ ratio 为 0，不加成 |
| 查询词元去重 | 分母用 `set(q_tokens)` 的大小，否则多关键词会稀释比例 |
| 落点 1 | `retrieve_chunks_in_doc` 的 `rank_ids`（**主目标**，生产 `retrieval_in_document`） |
| 落点 2 | `search_chunks` 的 `chunk_score`（顺带影响它的 `doc_score` 派生，保持两处口径一致） |
| 不要动 | `build_knowledge_block`（输出格式不变，`chars_count` 不变） |

### 6.3 验收

```powershell
# 先离线回归
.\.venv\Scripts\python.exe smoke_orchestrator.py                 # 18/18
# 再录全量（约 $2 / 20 分钟）
.\.venv\Scripts\python.exe -m eval.runner
```

| 判据 | 目标 |
|---|---|
| 全量通过率 | ≥64/80（不低于 `4d53ba91`） |
| `ctx_recall` | ≥0.80（不低于基线） |
| `multi_hop` | 保持 10/10 |
| `contain` | 不降 |
| `replay` | **预期变红**（排序变了，属预期），之后重录基线 |

---

## 7. 遗留

| # | 事项 | 说明 |
|---|---|---|
| 1 | 标题加权的锚点偏置（35%） | 需真实录制验证；必要时把 `must_contain_any` 从整串改成"名称+数值"再测一次 |
| 2 | `system` 的 `R@1` 掉一格 | 录制里确认是哪条用例，判断是"章节同名不同内容"还是加权重了 |
| 3 | α 只扫到 4 | 曲线在 3 饱和，但未验证 α<0.5 的温和档 |
| 4 | 未区分实词/虚词双字 | 005 §4.2 留下的问题；如果录制里 `multi_turn` 仍差，再考虑对高频双字降权 |
| 5 | 文档级索引的变化未建模 | bench 的 `in_doc` 用旧文档索引选 top-1，backend 改分词后这一层会变 |

---

## 8. 如何复现

```powershell
# 生产形态的 α 曲线（P1）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p1 `
    --heading-alpha 0.5 --heading-alpha 1 --heading-alpha 2 --heading-alpha 3 --heading-alpha 4 `
    --retriever in_doc `
    --retriever in_doc_heading_a0.5 --retriever in_doc_heading_a1 `
    --retriever in_doc_heading_a2 --retriever in_doc_heading_a3 --retriever in_doc_heading_a4 `
    --out-dir eval/bench/w3b

# 全局 + 组合变体
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p1 `
    --heading-alpha 3 `
    --retriever chunk_global --retriever chunk_global_bi `
    --retriever chunk_global_heading_a3 --retriever chunk_global_bi_heading_a3 `
    --out-dir eval/bench/w3b

# 二跳
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p3 `
    --probe eval/bench/probe.jsonl --heading-alpha 3 `
    --retriever chunk_global --retriever chunk_global_bi --retriever chunk_global_bi_heading_a3 `
    --out-dir eval/bench/w3b
```

> 产物放 `eval/bench/w3b/` 子目录，**不要**用 `eval/bench`：文件名只含 `cases_hash`，会覆盖 003 的 W1 基线。

---

## 9. 版本链

| 项 | 值 | 说明 |
|---|---|---|
| `code_hash` | `c0b4da1a53421ece` | 本轮（`eval/` 加 `in_doc` 与 heading 变体） |
| `prompt_hash` | `96bdd418ef7e4509` | 与 004 定版相同（本轮未动提示词） |
| 上一版 `code_hash` | `d177109b854b238c` | 005（bigram A/B 装置） |
