# 交接文档（W6 / 台阶 4 起点）

> 用途：新会话从这里开始。读完这一份，再打开 `docs/iterations/011-stage3-closeout.md`（阶段三收口）
> 与 `docs/iterations/010-w5-citation.md`（引用溯源）即可接手。
> 本文件不替代迭代记录，只做"现在在哪、东西在哪、下一步怎么走"。

---

## 0. 当前状态（一屏）

| 项 | 值 |
|---|---|
| 项目 | `D:\code\maplestory_qa`，Agent 版《冒险岛》知识问答 |
| 阶段 | **台阶 3「检索与数据质量」已收口**（2026-11-28，见 011） |
| 用例集 | **84 条 / 90 轮**，`cases_hash = 0b3c03b3948258e6` |
| **定版 run** | **`bench_out/runs/df627e1f`**：**88/90（97.8%）** |
| **当前 HEAD** | `code_hash = 6426c19752222a3d`、`prompt_hash = 6221752e56facc3f`、`cases_hash = 0b3c03b3948258e6` —— **与定版 run 完全一致**（回放 235/235，0 差异） |
| 数据 | `db/robot.db` 46MB，`boss_info` 93 行，`sha1=19e988e2e6fd9d44`（**未提交**，见 §7 坑 1）；`knowledge/` 67 文件 `sha1=cb981de048e5607c` |
| 已知缺口 | ①`multi_hop` 工具/轮 **5.70**（目标 ≤4.0，**已判定接受**）；②散文引用无法机械核验（39/529）；③`job-phantom-hexa` 小节歧义 |
| 下一步 | 台阶 4（多轮/跨轮），或 §6 的 backlog |

---

## 1. 阶段三最终成绩

| 支柱 | 指标 | 定版值 | 判定 |
|---|---|---|---|
| 检索质量 | `doc_recall` / `ctx_recall` | 0.98 / 0.96 | ✅ |
| 数值交给工具 | `boss_numeric` | 10/10（一个数据源，见 011 §2） | ✅ |
| 引用溯源 | `citation_ok` / 数字可溯源率 | 10/10 / 99.0% | ✅ |
| 效率（002 §4.4） | `multi_hop` 工具/轮 ≤4.0 | **5.70**（8/10 通过） | ⚠️ **接受未达标** |

三根支柱的全部证据在 `011 §1`（含与 W4、W5 定版的逐项对比）。

**能干的**：机制解释、技能名/节点名、BOSS 数值（`boss_info`）、答案逐条标出处。
**不能干的**：技能数值精确查询、等级经验、火焰成本 —— 按 011 §2 移出范围。

---

## 2. 代码地图

### 2.1 backend

| 文件 | 职责 | 备注 |
|---|---|---|
| `backend/knowledge/retrieval.py` | 检索、片段渲染 | 片段头带 `doc_id#序号`；`resolve_doc_id` 容忍 `#序号`/结尾连字符/下划线 id |
| `backend/knowledge/numeric.py` | 数字记号抽取（纯函数） | 工具体与核验器共用，避免两套正则 |
| `backend/knowledge/boss_db.py` | BOSS 数值层 | `rows_by_ids()` 供核验旧录制 |
| `backend/tool/tools_impl/knowledge.py` | 5 个检索工具 | `RETRIEVAL_TOOL_NAMES` |
| `backend/tool/tools_impl/boss.py` | BOSS 工具 | `structured` 含 `boss_ids` + `numbers` |
| `backend/tool/dispatcher.py` | 工具注册 | `structured` 不进模型上下文 |
| `backend/prompts/system.py` | 系统提示词 | 引用规则 + 数字照抄 + 交付前自查 |
| `backend/config.py` | 设置 | `max_chars_per_tool_call=6000`（6000→6400 试过，漂移更大，已回退） |
| `backend/analysis/`、`app/` | **死代码**（零真实 import） | 见 §6 第 5 条 |

### 2.2 eval（量具）

| 文件 | 职责 |
|---|---|
| `eval/verify.py` | 数字可溯源率 / 引用核验 / 锚点片段级体检（三个入口） |
| `eval/metrics.py` | 判定与报告；`citation_ok` 三分类；`--show-citations` |
| `eval/case.py` | 用例 schema（`expect_citations`）；`norm()` 会抹 markdown 记号 |
| `eval/record.py` | 录制形状 + `code/prompt/cases/data` 四类指纹 |
| `eval/bench_core.py` / `retrieval_bench.py` | 回放、探针、自检（`--ignore-chars` 用于改输出格式时） |
| `eval/runner.py` | 采集（**必须 `--run-dir bench_out/runs`**，见坑 2） |

---

## 3. 迭代记录链

| 文档 | 一句话 |
|---|---|
| 001~009 | 工具化 → Agent 循环 → 检索基准 → 跨文档粗搜 → 分词 → 标题加权 → 合刀 → W3 收口 → W4-BOSS |
| 010 | **W5 引用溯源**：量具三种模式 + 片段头带序号 + 提示词契约 + 用例修正；引用 0→588 |
| 011 | **阶段三收口**：定版 `df627e1f`、唯一缺口（多跳效率）判定接受、数据范围裁剪 |

**run 版本链**

| run | 说明 | 通过 |
|---|---|---|
| `d0e21690` | W4 定版（`code=9424f0…`） | 88/90 |
| `49b93963` | W5 定版（`code=56317f…`，早于 `resolve_doc_id` 修复） | 88/90 |
| **`df627e1f`** | **阶段三定版（`code=6426c1…`，与 HEAD 一致）** | **88/90** |

---

## 4. 评测怎么用

```powershell
$env:PYTHONIOENCODING="utf-8"

# 全量（**必须落 bench_out**，见 §7 坑 2）
.\.venv\Scripts\python.exe -m eval.runner --run-dir bench_out/runs

# 打分（不花钱）
.\.venv\Scripts\python.exe -m eval.metrics bench_out/runs/df627e1f
.\.venv\Scripts\python.exe -m eval.metrics bench_out/runs/df627e1f run_dir/d0e21690

# 引用逐条看
.\.venv\Scripts\python.exe -m eval.metrics --show-citations bench_out/runs/df627e1f job-phantom-hexa

# 数字可溯源率 / 引用核验 / 锚点体检
.\.venv\Scripts\python.exe -m eval.verify bench_out/runs/df627e1f
.\.venv\Scripts\python.exe -m eval.verify bench_out/runs/df627e1f --citations
.\.venv\Scripts\python.exe -m eval.verify bench_out/runs/df627e1f --anchors

# 回放（离线、$0）；改了输出格式时才加 --ignore-chars
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run bench_out/runs/df627e1f

# 冒烟
.\.venv\Scripts\python.exe smoke_orchestrator.py   # 18/18
.\.venv\Scripts\python.exe smoke_retrieval.py      # 5/5
```

**两条最容易读错的口径**

- `citation_ok` 的**分母只放声明了 `expect_citations` 的轮**（当前 10 轮）；
- 报告里 `其中纯散文引用（仅计数）` 必须与 `citation_ok` 一起读：散文没有数字/多词英文名可核，
  **没有参与判定**（定版 run：529 条里 39 条属此类）。

**噪声带**：80 轮规模下单轮翻转 ±5 是噪声；<3pp 的差异不要写结论；看逐轮翻转，不看总数。

---

## 5. 阶段三留下的三件事

1. **多跳效率未达标**（5.70 vs ≤4.0，已接受）：代价可量化 —— 定版 run 里 4 轮预算收口，
   其中 `hop-seren-holyfountain-to-bishop-01` 因此只拿到 2 篇里的 1 篇（011 §3）。
2. **散文引用无法核验**：529 条引用里 39 条只能计数。`citation_ok 1.00` ≠ "每条引用都验过"。
3. **`job-phantom-hexa` 小节歧义**：文档里"6 转 HEXA 强化核心"与"6 转精通核心"名字太像，
   跨 run 一过一败。

---

## 6. 下一阶段候选（按价值排序）

1. **多跳效率**：把导航压掉（`search_knowledge` 一次给够，或两跳题直接返回两篇的相关段）。
   判据不变：`multi_hop` 工具/轮 ≤4.0 且通过率不降。
2. **片段头去重**：`｜章节：{heading_path}` 与正文标题完全重复，每段白烧约 90 字符；
   删掉后 6000 预算能多装约 1 段/次。**$0 可验证**（`--ignore-chars` 回放证明注入集合只增不减）。
3. **引用闸门**：`citation_ok` 现在不进 `passed`。单开一轮 `--citation-gate` 看真实代价。
4. **跨轮证据**：`pool_retention` 仍只有 0.0 / 1.0 两种取值。
5. **死代码清理**：`backend/analysis/`（2 py）+ `app/`（5 py）**零真实 import**；
   README §116 已写明 `app/` 是旧原型、当前跑 `backend.main:app`。
6. `system` ctx 回归复现 / L1 的 K=2 实验（003 §7 W6 原列）。
7. 若以后要精确技能数值：`db/robot.db` 里**没有** `skills` 表，需从 62 篇 md 离线解析（011 §2）。

---

## 7. 已知坑（会浪费你半天的那种）

| # | 坑 | 说明 |
|---|---|---|
| 1 | **`db/robot.db` 的更新没有提交** | HEAD 里是 82 行粗值；工作区是 93 行带分段（`sha1=19e988e2e6fd9d44`）。新环境先验指纹，否则 `boss_numeric` 全红 |
| 2 | **DSH 沙箱只允许子进程写 `bench_out/` 与 `.smoke_traces/`** | `eval/`、`docs/`、`backend/`、`run_dir/` 对 Python 只读（ACL 正常，是沙箱策略）。所以**录制一律 `--run-dir bench_out/runs`**；源码/文档改动走工具侧写入 |
| 3 | **录制在 `bench_out/`，不在 `run_dir/`** | 且 `bench_out/` 会被清理 —— **要长期保存就手动复制出去** |
| 4 | `norm()` 会抹掉 `*` 与 `` ` `` | W5 加的：模型开始写 `**Ancient Slate Replica 除外**`，不抹会把正确答案判错。改它之前先读 docstring |
| 5 | `boss` 表与 `boss_info` 的 HP 有 143 处不一致 | 数值**只认 `boss_info`**，`boss` 只当别名源 |
| 6 | `eval/__pycache__` 写入报 `PermissionError` | 环境噪声，不影响结果 |
| 7 | PowerShell `Select-Object -First N` 触发 broken pipe | 退出码 1，不是命令失败 |
| 8 | 中文输出乱码 | 所有命令前置 `$env:PYTHONIOENCODING="utf-8"` |
| 9 | 冻结基线不要覆盖 | `eval/bench/*.json` 是 W1 凭证；新产物放 `eval/bench/<iter>/` 或 `bench_out/` |

---

## 8. 迭代纪律（沿用，别改）

1. 一次迭代**只改一个变量**；先写判据，再跑。
2. 每轮一份 `docs/iterations/00N-*.md`，头部六项：时间 / 用例集 / run / code_hash / prompt_hash / 结论。
3. 结论必须带**数字**，不能写"感觉变好了"。
4. <3pp 视为噪声；单轮翻转让证据说话。
5. 改断言要能说清"这是假失败"，否则就是自欺（008 §7）。
6. 每次改完：`smoke_orchestrator` + `smoke_retrieval` + `--mode replay`。
7. **量具先自证**（W5）：核验器先在"已知答案"上判对，再去量模型。
8. **口径变更与能力变更分两次交付**（W5）：先出指标，再决定要不要进 `passed`。
9. **未达标的项要显式写"接受"而不是"通过"**（011 §3 的做法：记录代价 + 记录理由）。

---

## 9. 新会话的第一组命令

```powershell
$env:PYTHONIOENCODING="utf-8"

# 1) 环境自检
.\.venv\Scripts\python.exe smoke_orchestrator.py      # 期望 18/18
.\.venv\Scripts\python.exe smoke_retrieval.py         # 期望 5/5

# 2) 量具自检 + 回放（都应全绿，无"预期差异"）
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode selfcheck --run bench_out/runs/df627e1f
# 期望：5 项 PASS
.\.venv\Scripts\python.exe -m eval.retrieval_bench --mode replay --run bench_out/runs/df627e1f
# 期望：检索 235/235 + 目录 29/29 + BOSS 23/23

# 3) 数据指纹
.\.venv\Scripts\python.exe -c "from backend.knowledge.boss_db import db_fingerprint; print(db_fingerprint())"
# 期望：rows=93, sha1=19e988e2e6fd9d44

# 4) 确认当前 HEAD == 定版 run
.\.venv\Scripts\python.exe -c "from eval.record import code_hash, prompt_hash; print(code_hash(), prompt_hash())"
# 期望：6426c19752222a3d  6221752e56facc3f

# 5) 确认分数与三个量具
.\.venv\Scripts\python.exe -m eval.metrics bench_out/runs/df627e1f
# 期望：88/90、citation_ok 10/10、39 条纯散文引用
.\.venv\Scripts\python.exe -m eval.verify bench_out/runs/df627e1f
.\.venv\Scripts\python.exe -m eval.verify bench_out/runs/df627e1f --citations
```

---

## 10. 一句话交给下一位

> 阶段三收了：**88/90、`citation_ok` 10/10、数字可溯源率 99.0%、回放 0 差异**。
> 唯一的缺口是多跳效率（5.70 vs ≤4.0），**已显式判定"接受"并记下了它的代价**——
> 别把它当成"已通过"。
> 下一步优先做那两件**不花钱就能量到收益**的事：压掉导航链（多跳 ≤4.0）、
> 删掉片段头里与正文重复的 `章节：`（每段省 90 字符）。
