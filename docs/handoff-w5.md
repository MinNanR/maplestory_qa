# W5 交接文档

> 用途：新会话从这里开始。读完这一份，再打开 `docs/iterations/009-w4-boss.md` 即可接手。
> 本文件不替代迭代记录，只做"现在在哪、东西在哪、下一步怎么走"。

---

## 0. 当前状态（一屏）

| 项 | 值 |
|---|---|
| 项目 | `D:\code\maplestory_qa`，Agent 版《冒险岛》知识问答 |
| 阶段 | 台阶 3「检索与数据质量」 |
| 用例集 | **84 条 / 90 轮**，`cases_hash = f1d429b3656b7281` |
| 定版 run | **`run_dir/d0e21690`**：**88/90（97.8%）** |
| 当前代码 | `code_hash = 42a51ae4599a0f52`、`prompt_hash = f26565ca9e9ae4b7`（含数据指纹，尚未跑过新 run） |
| 数据 | `db/robot.db` 46MB，`boss_info` 93 行，**`sha1=19e988e2e6fd9d44`（未提交，见 §7）** |
| 已知失败 | 2 轮：`job-phantom-hexa`（证据在上下文却没写进答案）、`patch-271-collab`（只搜 1 次） |
| 下一步 | **W5：引用溯源 + 机械核验** |

---

## 1. 阶段目标与完成度

台阶 3 三根支柱：

| 支柱 | 状态 |
|---|---|
| 检索质量（分词 / 加权 / 融合） | ✅ W3 定版：`doc 0.986 / ctx 0.936` |
| 数值交给工具 | 🚧 W4 只做了 **BOSS 数值**（10/10）；技能/等级/火焰成本表未接 |
| **引用溯源** | ❌ **未开始 —— W5 的全部内容** |

对话式验收（002 §7）里已经达成：全量 ≥80%、两条 multi_hop 转 PASS、回放逐位一致、成本不失控。
尚未达成：答案里的数值无法**机械核验**——现在只能靠 `must_contain_any` 做字符串匹配。

---

## 2. 代码地图

### 2.1 backend

| 文件 | 职责 | 关键点 |
|---|---|---|
| `backend/knowledge/retrieval.py` | 文档/片段检索 | `tokenize`（单字+双字）、`Bm25Index`、`_rank_chunks`（标题加权 α=3）、`search_chunks`（按文档归并）、`resolve_doc_id`（下划线归一+候选）、`build_knowledge_block`（**按渲染长度**截断，返回 `(text, kept)`） |
| `backend/knowledge/boss_db.py` | BOSS 数值数据层 | 只读 sqlite、懒加载 93 行、`_BY_NAME/_BY_BASE/_ALIAS`、`Stage`/`BossRow`、`build_boss_info_chunk`（数字展开）、`db_fingerprint()` |
| `backend/tool/tools_impl/knowledge.py` | 检索工具 | 5 个工具 + `RETRIEVAL_TOOL_NAMES` |
| `backend/tool/tools_impl/boss.py` | BOSS 工具 | `read_boss_catalog`、`retrieve_boss_info`、`BOSS_TOOL_NAMES` |
| `backend/tool/dispatcher.py` | 工具注册与 schema | docstring → 工具描述；`ToolOutput(text, structured)`，**structured 不进模型上下文** |
| `backend/prompts/system.py` | 系统提示词 | 检索入口、数据入口（BOSS）、纪律、答复风格；`WRAP_UP_NOTE` |
| `backend/config.py` | 设置 | `heading_alpha=3.0`、`chunk_search_top_n_docs/per_doc`、`max_chars_per_tool_call=6000`、预算项 |

### 2.2 eval（量具）

| 文件 | 职责 |
|---|---|
| `eval/case.py` | 用例 schema + `validate_cases`（doc_id 存在性、锚点可达性、mca 可达性、multi_hop 语义） |
| `eval/runner.py` | 跑全量并落 `run_dir/<id>/` |
| `eval/metrics.py` | `judge_turn`：doc/ctx/contain/retrieval_ok/min_tool_calls |
| `eval/record.py` | 录制形状 + `build_meta`（`cases_hash/code_hash/prompt_hash/data_sources`）+ `--show` 工具 |
| `eval/retrieval_bench.py` | CLI：`ledger / replay / probe / selfcheck / parity` |
| `eval/bench_core.py` | 检索器构造、回放分类（检索/目录/BOSS）、离线判定 |
| `eval/bench/*.json` | W1 冻结基线（**不要覆盖**，新产物放 `eval/bench/<iter>/`） |

### 2.3 数据

| 资产 | 说明 |
|---|---|
| `knowledge/` | 67 个 md，62 篇文档；`boss/` 只有 3 篇（卡洛斯/塞伦/黑魔法师） |
| `db/robot.db` | 30 张表；**只有 `boss_info` / `boss` / `boss_nickname` 被接入**；`lv_exp(101)`、`exp_stage(90)`、`flame_cost(932)` 是现成的下一批数值源 |

---

## 3. 迭代记录链

| 文档 | 一句话 |
|---|---|
| 001 | 工具化：检索工具与 `ToolOutput` 契约 |
| 002 | Agent 循环：预算、收口、事件流 |
| 003 | 检索质量基准：`doc_recall / perfect / anchor_hit / MRR` |
| 004 | 跨文档粗搜（W2）：`search_chunks` + `chunk_global` 上限 |
| 005 | 分词粒度 A/B：bigram 只解决"定位"（R@1 +0.11，A@k +0.01） |
| 006 | 标题加权 A/B：`A@5` 0.61→0.72（α=3 拐点） |
| 007 | 两刀一起进 backend：68/80，`ctx` 0.80→0.90 |
| 008 | 断言复核 + 输出预算 + doc_id 解析：78/80；**明确"停止靠改用例提分"** |
| 009 | W4-BOSS：数值数据层 + 工具 + 10 条用例 + 回放 BOSS 类：88/90 |

**run 版本链**

| run | cases | prompt | code | 通过 |
|---|---|---|---|---|
| `c5c44bed` | `649e…` | `0b70f3…` | `bb7c18…` | 64/80 |
| `4d53ba91` | `649e…` | `96bdd4…` | `f7c115…` | 64/80 |
| `3f6c894c` | `649e…` | `96bdd4…` | `7800cf…` | 68/80 |
| `ceab99dd` | `4f56…` | `499b27…` | `a5a6b5…` | 71/80 |
| `1ae231a4` | `5c71…` | `499b27…` | `55e31d…` | 76/80 |
| `f749f56c` | `009cf9…` | `11c646…` | `2b0abc…` | 78/80 |
| `794e7274` | `5d6a…` | `c94cea…` | `d5e8ae…` | 84/90 |
| **`d0e21690`** | **`f1d429…`** | **`f26565…`** | **`9424f0…`** | **88/90** |

> `d0e21690` 之后又加了数据指纹（`code_hash=42a51ae…`），**还没有跑过新 run**；
> 下一次 run 会是第一个带 `meta.data_sources` 的。

---

## 4. 评测怎么用

```powershell
# 全量（约 $2 / 20 分钟）
.\.venv\Scripts\python.exe -m eval.runner

# 看报告（不花钱，读已有录制）
.\.venv\Scripts\python.exe -m eval.metrics run_dir/d0e21690
# 与基线对比（第二个参数；|d|<0.03 视为噪声）
.\.venv\Scripts\python.exe -m eval.metrics run_dir/d0e21690 run_dir/f749f56c

# 看某条用例的检索名次（哪个检索器排第几）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --show-scores job-phantom-hexa

# 回放（离线、$0）：验证工具层能否逐位重现
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run run_dir/d0e21690

# 生产函数 vs bench 变体（搬运校验）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode parity --input p1

# 离线检索基准（不给 --heading-alpha 时不注册加权变体）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode probe --input p1 --out-dir eval/bench/w5

# 冒烟（不联网、不花钱）
.\.venv\Scripts\python.exe smoke_orchestrator.py   # 18/18
.\.venv\Scripts\python.exe smoke_retrieval.py      # 5/5
```

**指标口径**：`doc_recall` 只看 `expect_doc_ids`；`ctx_recall` 的分母是锚点数，`None ≠ 0`；
`contain_pass` 由 `must_contain*` 决定；BOSS 类用例不声明 doc，`doc_recall=None`。

**噪声带**：80 轮规模下单轮翻转 ±5 是噪声；**小于 3pp 的差异不要写结论**。
判定改动有没有效，优先看"同一批用例的逐轮翻转"，而不是总通过率。

---

## 5. 当前两轮失败（W5 的靶子）

### `job-phantom-hexa`（`doc=1.0, ctx=1.0`，答案却没写）

问"幻影的 6 转 HEXA 强化核心包含哪些技能"，锚点 `Luck of the Draw` **已经在注入上下文里**，
但答案写的是"幻影篇只有精通核心，没有 HEXA 强化核心小节"，四个技能名一个没写。

→ **模型拿到了证据却没使用**。这不是检索问题，是"证据 → 答案"的传导问题。

### `patch-271-collab`（`doc=1.0, ctx=0.0`，只搜 1 次）

问 V.271 联动内容，答案只答了联动主题（Frieren），没答用例要的联动任务名；全轮只调了 1 次
`search_knowledge` 就收口。

→ **取证不足**：模型认为"主题说了就够了"，没有深取。

**这两轮正好是 W5 要解决的：如果答案必须引用 `[doc_id#chunk]`，第一轮就会暴露"引用的片段里没有那个名字"，
第二轮则会因为"无法引用任务名"而被迫多搜一次。**

---

## 6. W5：引用溯源 + 机械核验（建议方案）

### 6.1 目标

1. 答案里的每条**事实**都能指回具体的 `doc_id#chunk`（或 `boss_db:<name>`）；
2. 评测端能**机械判定**这种引用是否成立（不依赖 LLM 打分）；
3. 引用不成立时，答案判失败——把"编造/漏用证据"变成可测的失败，而不是靠人眼看。

### 6.2 关键机会：先在**已有录制**上离线做

`TurnRecord` 里已经存了 `injected_chunk_ids` 和 `injected_chunk_texts`（见 `eval/record.py`）。
所以核验器可以完全离线、零成本地在 `d0e21690` 上跑出基线：

```
答案里的每个数字 → 在已注入片段里找它来自哪一段 → 命中率
```

建议第一步就做这个 `eval/verify.py`（纯函数），先量出"现在的答案有多少数字找不到出处"。
没有这个基线，就不知道 W5 改完有没有用。

### 6.3 建议的实现顺序

| 步 | 内容 | 验收 |
|---|---|---|
| 1 | `eval/verify.py`：解析答案里的数字（含千分位、百分比、`12.6M` 这类缩写），在 `injected_chunk_texts` 里查出处 | 在 `d0e21690` 上产出"数字可溯源率"基线 |
| 2 | 答案格式契约：数值/技能名句末标 `[doc_id#chunk_id]` | 手工看 3 条样例是否自然 |
| 3 | 提示词加引用规则（含 BOSS 数据用 `[boss_db:名称]`） | 不破坏现有 88/90 |
| 4 | `metrics.judge` 增加 `citation_ok`：引用的 chunk 必须在本轮注入集合里，且该数字确实出现在被引片段 | 新字段进报告/产物 |
| 5 | 用例加 `expect_citations: true`（先只加在数值/技能类） | `citation_ok ≥ 0.9` |
| 6 | 一次全量 | ≥86/90，且两轮靶子至少有一轮变化 |

### 6.4 需要先定的设计问题

1. **引用格式**：`[doc_id#chunk_id]` 太长（id 本身可能 30+ 字符），模型会不会写成 `[skill_phantom#12]`？
   备选：只标 `[doc_id]` + 片段序号。**建议先用完整 `doc_id#chunk_id`，失败率太高再退化。**
2. **数字归一**：`12,600,000` / `1260万` / `12.6M` 要不要等价？W5 的目标是"精确"，建议
   **只认完全一致的写法**，并在提示词里要求照抄。
3. **BOSS 数值没有 chunk**：用 `[boss_db:扎昆(普通)]` 这种独立来源标记，核验时查结构化输出。
4. **引用是否强制全篇**：建议只对"数值 / 技能名 / 条目名"强制，避免每句话都带引用把答案撑爆。
5. **核验失败怎么呈现**：判 `contain_pass=False` 还是单独一个 `citation_ok` 指标？
   建议**两者分开**——否则分不清"答错"和"没标出处"。

### 6.5 不要做的事

- 不要让 LLM 当裁判判定引用是否成立（不可复现）；
- 不要为了通过率把 `must_contain_any` 继续放宽（008 §7 已定过这条纪律）；
- 不要在没有离线基线的情况下直接花 $2 跑全量。

---

## 7. 已知坑（会浪费你半天的那种）

| # | 坑 | 说明 |
|---|---|---|
| 1 | **`db/robot.db` 的更新没有提交** | HEAD 里的版本是 82 行、HP 为粗值（`3.8M`）；当前工作区是 93 行、带分段（`3.832M(1.632M+2.2M)`）。**新环境必须先拿到这份库**（`sha1=19e988e2e6fd9d44`），否则 `boss_numeric` 会全红、`retrieve_boss_info('卡琳(普通)')` 数值也会不同。46MB 二进制，建议 LFS 或打包分发 |
| 2 | `boss` 表与 `boss_info` 的 HP 有 143 处不一致 | 数值**只认 `boss_info`**，`boss` 只当别名源 |
| 3 | `eval/__pycache__` 写入报 `PermissionError` | 环境噪声，不影响结果 |
| 4 | PowerShell `Select-Object -First N` 会触发 broken pipe | 退出码 1，不是命令失败 |
| 5 | 录制目录可能需要手动搬 | 早期 agent 进程写 `run_dir/` 会 PermissionError，先录到 `bench_out/runs/` 再移动 |
| 6 | 中文输出乱码 | 所有命令前置 `$env:PYTHONIOENCODING="utf-8"` |
| 7 | 冻结基线不要覆盖 | `eval/bench/*.json` 是 W1 凭证；新产物放 `eval/bench/<iter>/` |
| 8 | `--out-dir eval/bench` 会覆盖同名产物 | 文件名只含 `cases_hash` |

---

## 8. 迭代纪律（沿用，别改）

1. 一次迭代**只改一个变量**；先写判据，再跑。
2. 每轮一份 `docs/iterations/00N-*.md`，头部六项：时间 / 用例集 / run / code_hash / prompt_hash / 结论。
3. 结论必须带**数字**，不能写"感觉变好了"。
4. <3pp 视为噪声；单轮翻转让证据说话（看 `+`/`-` 列表，不看总数）。
5. 改断言要能说清"这是假失败"，否则就是自欺（008 §7）。
6. 每次改完：`smoke_orchestrator` + `smoke_retrieval` + `--mode replay`。

---

## 9. 新会话的第一组命令

```powershell
$env:PYTHONIOENCODING="utf-8"

# 1) 环境自检
.\.venv\Scripts\python.exe smoke_orchestrator.py      # 期望 18/18
.\.venv\Scripts\python.exe smoke_retrieval.py         # 期望 5/5

# 2) 量具自检（对定版 run 回放，应全绿）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run run_dir/d0e21690
# 期望：检索 251/251 + 目录 15/15 + BOSS 18/18

# 3) 数据指纹（确认拿到的是同一份库）
.\.venv\Scripts\python.exe -c "from backend.knowledge.boss_db import db_fingerprint; print(db_fingerprint())"
# 期望：rows=93, max_id=93, size=46063616, sha1=19e988e2e6fd9d44

# 4) 确认当前分数（不花钱，只看已有录制）
.\.venv\Scripts\python.exe -m eval.metrics run_dir/d0e21690
# 期望：88/90
```

---

## 10. 一句话交给下一位

> 检索已经够用了（`ctx 0.936`），数值链路也有了第一条（BOSS 10/10）。
> 现在缺的是**证据的最后一公里**：答案里的数字能不能指回它来自哪一段。
> W5 不要先跑全量，先把 `eval/verify.py` 在 `d0e21690` 上跑出一个"数字可溯源率"的基线。
