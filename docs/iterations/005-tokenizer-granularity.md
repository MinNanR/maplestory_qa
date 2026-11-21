# 005 — 分词粒度：单字 vs 单字 + bigram（W3-a 前半）

| 项 | 值 |
|---|---|
| 时间 | 2026-11-18 |
| 用例集 | 74 条 / 80 轮（`cases_hash = 649e4c3d8b863864`，与 002/003/004 相同） |
| 本次 run | **无录制**。全部离线：零 LLM、$0、秒级 |
| 对照 | `chunk_global`（单字） vs `chunk_global_bi`（单字 + 相邻双字），**同一次 run 内** |
| code_hash | `d177109b854b238c`（只改 `eval/`） |
| prompt_hash | `96bdd418ef7e4509`（未变，与 004 定版相同） |
| 结论 | **bigram 买"定位"，不买"取数"**：P1 `R@1` +0.11、`MRR` +0.11；P3 `R@1` +0.10；`A@5` 仅 +0.01。**暂不进 backend**，与 W3-b 合并后再付一次重录成本 |

---

## 0. 一句话摘要

把 CJK 分词的粒度从"单字"换成"单字 + 相邻双字"，**文档级排序显著变好，片段级锚点召回几乎不动**。
因此它解决不了 004 §7 里 A 组那 7 轮（`doc=1.0` 但 `ctx=0.0`），只能改善"哪篇文档排第一"。

---

## 1. 假设与判据

004 §7 把 16 轮失败分成五组，其中 **A 组 7 轮**（文档对了、锚点片段没进来）和 B1 3 轮（改写）都与"检索粒度"有关。
本轮只验证一个变量：

> **假设**：CJK 单字分词把"强化核心"拆成 4 个独立字，词序信息全丢；
> 加入相邻双字（bigram）能恢复一部分词序，从而提高**文档选择**与**片段选择**的准确率。

判据（改动前先写死，避免事后解释）：

| 判据 | 阈值 | 结果 |
|---|---|---|
| P1 `R@1` | ≥ +5pp 才算有效 | **+11pp** ✅ |
| P1 `MRR` | 同上 | **+0.11** ✅ |
| P1 `A@5` / `A@20` | 只要不降 | +0.01 / +0.01（基本不动） |
| P3 `R@1` | 同上 | **+10pp** ✅ |
| 变差的轮数 | 明显少于变好的 | 2 vs 12 ✅ |

---

## 2. 器械：为什么必须同一次 run

分词器是**被测变量**。如果"跑一次单字基线 → 改代码 → 再跑一次双字"，两次之间
`temperature`、知识库 mtime、缓存都可能变，结论就不可归因（002 §3.3 的教训）。

所以 `make_retrievers` 现在**一次建两份索引**，同时注册两个检索器：

```python
chunk_index    = _build_index(tokenize)            # backend:cjk_char
chunk_index_bi = _build_index(_tokenize_uni_bi)    # bench:cjk_char+bigram
```

| 检索器 | tokenizer（写进产物） | 实现 |
|---|---|---|
| `chunk_global` | `backend:cjk_char` | 调 backend 的 `tokenize`，索引在 bench 内建 |
| `chunk_global_bi` | `bench:cjk_char+bigram` | bench 内的 `_tokenize_uni_bi` |

分词器标识**逐检索器**记在 `retrievers.<name>.tokenizer` 与 `params.tokenizers` 里。
004 之前 `params` 里只有一个写死的 `"tokenize": "cjk_char"`——一旦出现变体，那个字段就会撒谎。

**代价**：索引构建 0.35s → 0.67s（5066 片段，两份）。可接受。

---

## 3. 结果

### 3.1 P1（用户原句，71 可判轮）

| 检索器 | R@1 | R@3 | R@5 | R@24 | MRR | A@5 | A@20 |
|---|---|---|---|---|---|---|---|
| `chunk_global`（单字） | 0.72 | 0.81 | 0.83 | 0.89 | 0.84 | 0.57 | 0.80 |
| `chunk_global_bi` | **0.83** | **0.89** | **0.89** | 0.89 | **0.95** | 0.58 | 0.81 |

名次分布（期望文档）：`rank=1` **55 → 65**，`2-3` 10 → 6，`miss` 16 → 16。

**R@24 完全不变（0.89）**——说明 bigram 没有把任何原本取不到的文档"变成取得到"，
它只是把**已经能取到的文档排到了更前面**。

### 3.2 P3（10 轮二跳）

| 检索器 | R@1 | R@3 | R@5 | R@24 | MRR |
|---|---|---|---|---|---|
| `chunk_global` | 0.60 | 0.80 | 0.90 | 0.90 | 0.72 |
| `chunk_global_bi` | **0.70** | 0.80 | 0.90 | 0.90 | **0.77** |

名次分布：`rank=1` 6 → 7。上限（`R@5=0.90`）没变——和 P1 同一个结论。

### 3.3 按类别（P1，R@1 / A@5）

| category | n | R@1 | A@5 |
|---|---|---|---|
| alias_typo | 6 | 1.00 → 1.00 | 0.50 → **0.33** |
| ambiguous | 2 | 0.00 → **0.50** | 0.50 → 0.50 |
| boss | 4 | 1.00 → 1.00 | 0.50 → 0.50 |
| **job_skill** | 24 | 0.75 → **1.00** | 0.67 → 0.71 |
| multi_hop | 10 | 0.27 → **0.42** | 0.47 → 0.52 |
| **multi_turn** | 12 | 0.67 → **0.62** | 0.42 → **0.33** |
| patch_note | 2 | 1.00 → 1.00 | 1.00 → 1.00 |
| system | 11 | 0.91 → 0.91 | 0.64 → **0.73** |
| **OVERALL** | **71** | 0.72 → **0.83** | 0.57 → 0.58 |

收益集中在 `job_skill`（R@1 0.75→1.00，24 轮）与 `ambiguous`；**`multi_turn` 反而变差**
（R@1 −0.05、A@5 −0.09），见 §4.2。

### 3.4 逐轮翻转（P1，只看 R@1）

```
变好 12 / 变差 2 / 不变 57
```

变差的两轮：

```
hop-patch-hexa-to-kinesis-01:t0     （长句、含 V.271 与专有名词）
multi-starforce-protect-01:t1      （追问："那有什么办法保护装备？"）
```

---

## 4. 机制解释

### 4.1 为什么"定位"涨、"取数"不动

排序依据是 BM25 分。bigram 给"两字连续出现"额外加分，这会**放大正确文档与错误文档之间的差距**
（同一个词在正确文档里是连续命中，在噪声文档里往往只命中单字），所以 top-1 明显变准。

但 `A@k` 问的是"锚点所在的那一片有没有进 top-k"。锚点片段本身在**它所属的那篇文档里已经与查询高度相关**；
bigram 让这篇文档整体更靠前，却**不改变这篇文档内部片段的相对顺序**——所以 `A@k` 基本不动。

> 一句话：bigram 是**文档级**信号，`retrieve_chunks_in_doc` 用的是**篇内片段级**排序，两者不是同一个问题。

### 4.2 为什么 `multi_turn` 反而变差

`multi_turn` 的第 2 轮多是短追问（"那有什么办法保护装备？"、"那阿黛尔怎么应对？"），
这类句子里大量是代词与虚词；bigram 会生成"那有""有什""什么"这类**高频无意义双字**，
在长文档上贡献噪声，把上一轮已经对焦的文档挤下去。

`alias_typo` 的 `A@5`（0.50→0.33）也属同类：短查询 + 大量噪声 bigram。

这条给 W3-b 一个明确约束：**加权必须能区分"实词双字"与"虚词双字"**，否则会把 multi_turn 继续往下拖。

---

## 5. 决定：暂不进 backend

三个理由：

1. **它修不了 A 组**。004 §7 的 A 组 7 轮是 `ctx=0`，而 bigram 对 `A@k` 只有 +0.01；
2. **进 backend 的代价是全局的**：改 `backend/knowledge/retrieval.py` 的 `tokenize` 会让
   `--mode replay` 的 149/149 变红（排序变了），必须重录一次全量基线（约 $2）；
3. **值得攒着一起付**：W3-b（heading 路径加权）大概率也要动 `tokenize` / `rank_ids`，
   两刀一起进，只重录一次。

因此本轮**只把变体留在 bench**，作为后续所有检索改动的对照装置。

---

## 6. 遗留

| # | 事项 | 说明 |
|---|---|---|
| 1 | `multi_turn` / `alias_typo` 的短查询被 bigram 拖累 | W3-b 的加权要排除高频虚词双字，或对短查询降权 |
| 2 | `A@k` 不动 = 篇内片段排序未被触及 | A 组 7 轮仍需 W3-b 或改 `retrieve_chunks_in_doc` 的排序 |
| 3 | 未测 `heading_path` 加权 | W3-b 的下一个变量，可用同一装置 |
| 4 | 纯 bigram（去掉 unigram）未测 | 预计会伤召回（单字兜底没了），作为反例保留 |
| 5 | 索引构建翻倍（0.35→0.67s） | 若将来同时跑更多分词变体，需要按需构建 |

---

## 7. 如何复现

```powershell
# P1：一次 run 同时出单字与 bigram 两行
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p1 `
    --retriever chunk_global --retriever chunk_global_bi --out-dir eval/bench/w3a

# P3：二跳词
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p3 `
    --probe eval/bench/probe.jsonl `
    --retriever chunk_global --retriever chunk_global_bi --out-dir eval/bench/w3a

# 量具自检（现在 determinism 覆盖 4 个检索器）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode selfcheck --run run_dir/c5c44bed
```

> 产物落到 `eval/bench/w3a/` 子目录，**不要**直接用 `--out-dir eval/bench`：
> 文件名只含 `cases_hash`，会覆盖 003 冻结的 W1 基线。

---

## 8. 版本链

| 项 | 值 | 说明 |
|---|---|---|
| `code_hash` | `d177109b854b238c` | 本轮（`eval/` 加 A/B 装置） |
| `prompt_hash` | `96bdd418ef7e4509` | 与 004 定版相同（本轮未动提示词） |
| 上一版 `code_hash` | `f7c11506341d9336` | 004 定版（`run_dir/4d53ba91`） |
