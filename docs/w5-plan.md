# W5 工作清单：引用溯源 + 机械核验

> 制定时间：2026-11-25
> 基线：`run_dir/d0e21690`（88/90）、`cases_hash=f1d429b3656b7281`、`code_hash=42a51ae4599a0f52`、`prompt_hash=f26565ca9e9ae4b7`
> 前置阅读：`docs/handoff-w5.md`、`docs/iterations/009-w4-boss.md`
> 本文只列**做什么、怎么验、花多少钱**。做完后按本文的编号写 `docs/iterations/010-w5-citation.md`。

---

## 0. 开工前必须先知道的三件事

这三条是我核对代码与 `d0e21690` 之后得到的**与 handoff §6 不一致**的结论。它们直接决定 W5 的排期顺序。

### 0.1 模型现在**根本看不到 chunk_id**，`[doc_id#chunk]` 今天写不出来

`backend/knowledge/retrieval.py:build_knowledge_block` 的片段头只有三种信息：

```
【片段 3/10｜doc_id: skill_phantom｜文档：幻影 Phantom 技能数据（maplestorywiki.net）｜章节：6 转精通核心（Mastery）/ Luck…】
```

- `with_doc_id=True` 只有 `search_knowledge` 用；`retrieval_in_document` / `retrieval_among_document` 连 doc_id 都不渲染；
- `chunk_id` 只走 `structured["chunk_ids"]`，**不进模型上下文**（`knowledge.py:113` 的注释已明确）。

→ 所以 handoff §6.3 的「步 2 答案格式契约」有一个前置条件没写：**必须先把片段序号放进片段头**。这是 W5-4，且它是纯可见性改动（不改排序、不改预算语义），可以用 replay/parity 证明"零行为变化"，**不必花跑 run 的钱**。

### 0.2 两个靶子都不是"引用问题"，是"证据没进上下文"

| 用例 | handoff 的诊断 | 实际证据 |
|---|---|---|
| `job-phantom-hexa` | "证据在上下文却没写进答案" | **错**。答案要的 `Ace in the Hole / Phantom's Mark / Rift Break` 在 `skill_phantom#84~87`；注入的是 `#77~83`（精通核心段）+ `#37/#38/#19`，**`#84~87` 一段都没进** |
| `patch-271-collab-01` | "只搜 1 次，取证不足" | **对**。期望串 `Grimoire Collection Missions` 在 `patch-271#20/#21`，两段都没进上下文 |

`job-phantom-hexa` 的 `ctx=1.0` 是**假绿**：锚点 `Luck of the Draw` 恰好出现在 `skill_phantom#83`（La Mort Carte 的技能描述里），而那一段与"HEXA 强化核心包含哪些技能"无关。**锚点在做「同文档、错片段」的命中**，doc 级校验（`anchor_report` 只算文档域）抓不到这种情况。

离线探针（$0，已跑）：

```
search_knowledge('Grimoire Collection Missions') → ['patch-271#20', 'skill_bow-master#2', …, 'patch-271#21']   ← 第 1 位就是答案段
retrieval_in_document(['Grimoire Collection Missions'], 'patch-271') → ['patch-271#20', 'patch-271#21', …]
```

→ 结论：**W5 如果把精力全放在"答案格式 + 提示词要求引用"，这两轮一轮都不会动。** 引用契约的作用是把它们的病根**暴露成指标**（"要写的名字引不出"≡"证据不在上下文"），真正的修复在 W5-9 / W5-10 / W5-11。

### 0.3 引用头会吃掉片段预算，必须先用 probe 量

`d0e21690` 的 251 次检索类调用，输出字符：中位数 **5422**，p90 **5908**，**27 次贴着 6000 上限**，平均每次约 **7 段**。

- 片段头每段 +4 字符（`#84`）≈ **+28 字符/次**（0.5%），但尾部 19% 的调用已在 200 字符以内 → 会让少数调用**少注入 1 段**；
- 反向优化：把 `｜文档：幻影 Phantom 技能数据（maplestorywiki.net）` 换成 `#seq`，每段**净省约 28 字符**。

→ W5-4 落地前先跑 probe，量「加 seq 前/后注入片段集合是否一致」。若不一致，才考虑把 `max_chars_per_tool_call` 6000 → 6400，**且不许与引用规则一起改**（一次一个变量）。

---

## 1. W5 的一句话目标

> 让答案里的每条事实都能指回 `doc_id#chunk`（或 `boss_db:<名称>`），让评测端**不靠 LLM** 判定这种引用是否成立，并把"引用不成立"变成可计数的失败。
> 副产品：被这套量具暴露出来的两处取证缺口（假绿锚点、深取不足）在 W5 内修掉。

---

## 2. 工作清单

> **执行状态（2026-11-26）**：15 项全部落地。实测数字与结论见
> `docs/iterations/010-w5-citation.md`；下面是计划原文（保留，便于对照当初的判断）。
> 两处判断被实测推翻：①`job-phantom-hexa` 不是"没用证据"而是**假绿锚点**（证据没进上下文）；
> ②答案里的数字**不存在编造问题**（基线 97.9% 逐字来自注入片段），W5 真正要解决的是
> "抄来的数字没有出处"。

标记说明：**$0** = 离线、不联网、可反复重算；**$** = 走真实 API。
每项都给了「改哪里 / 验收判据 / 依赖」。**判据不满足就不许进下一项。**

### 2.0 落点：哪些改 eval，哪些必须改 backend

除 `W5-4` / `W5-4s` / `W5-5` / `W5-10`（以及条件性的配置项 `W5-4c`）之外，**其余任务全部落在 eval 侧、用例数据或文档**。

| 类别 | 任务 | 落点 | 为什么必须在这一侧 |
|---|---|---|---|
| **硬需求** | W5-4 片段头加序号 | `backend/knowledge/retrieval.py:build_knowledge_block.render`（+ `knowledge.py` 三处调用） | `chunk_id` 现在只走 `structured`、**不进模型上下文**。不把它渲染进片段头，模型**物理上写不出** `[doc#chunk]` —— eval 侧无论怎么改都造不出这个信息 |
| **硬需求** | W5-5 + W5-10 引用规则 / 深取规则 | `backend/prompts/system.py` | 让模型"愿意且会写"引用，只能在系统提示词里要求；eval 侧只能**事后核验**，不能**产出**引用 |
| **条件性** | W5-4c 提高 `max_chars_per_tool_call` | `backend/config.py` | 仅当 probe 证明片段头会挤掉片段时才动（6000 → 6400） |
| **条件性** | W5-4s BOSS 数值进 `structured` | `backend/tool/tools_impl/boss.py:67-69` | 让 BOSS 核验**在录制内自洽**，不依赖"当前那份库"（见下方发现 B） |
| **eval 侧** | W5-1/2/3/6/7/8/9/11/12/13/14/15 | `eval/*.py`、`eval/case/*.jsonl`、`docs/` | 量具、口径、用例数据：都是"读录制 / 读库"的纯函数，本来就属于这一侧 |

**一句话**：**量具**可以 100% 落在 eval 侧（§3 的最小可交付就是全 $0、一行 backend 都不碰）；**契约**（让模型真的写出引用）必须动 backend 两处，但都极小 —— 一处渲染、一处提示词。

**发现 A：`injected_chunk_ids` 是如实的，量具不会建在伪证据上**（核过三处）

- `dispatcher.py:114` 明确「调度层不参与截断」（`max_chars` 由各工具自己管）；
- `loop.py:248` 的 `tool_chars_remaining` **只记账、不裁文本**（只用于收口判定）；
- `execution.py:96-99` 把工具返回的 `structured` 原样写进 span，`runner.py:111` 再从中取 `chunk_ids`。

所以「录制里记了某片段」≡「该片段完整进了模型上下文」。W5-1/3 的基线可信。
**唯一前提**是 `runner.py:130` 的 id↔text 对齐，W5-1 里必须断言等长（见 §2 阶段 0 口径第 5 条）。

**发现 B：BOSS 的 `structured` 少了一个已经设计好的字段**

`boss_db.py:42` 写着 `hp_raw: str  # 12.6M(5.6M+7M) ← 原文，只进 structured，不进正文`，
但 `boss.py:69` 实际只发 `{"boss_ids": [...]}`。也就是说「数值进 structured 给评测用」这件事**设计上有、实现上漏了**。

补上是一行的事，补上之后 BOSS 数字核验可以直接读录制，不必回查当前库。
回查的隐患很具体：`db/robot.db` 是**未提交的工作区版本**（§7 坑 1），用当前库核验旧录制，库一变核验结论就跟着变 —— 那就不叫"可复现"。

**刻意不做的三处 backend 改动**（避免过度工程）

1. **不在 dispatcher / 工具体里校验引用** —— `dispatcher.py:22` 的设计约定就是「只透传 structured、不解释键」，把评测语义塞进去会让工具层同时承担两种职责；
2. **不在 orchestrator 里给答案补引用** —— 等于伪造证据，核验器立刻失去意义；
3. **不为引用新增工具** —— 模型已有 `retrieval_in_document`（离线已验证够用），加工具只会改 `prompt_hash` 并多花一轮。

> backend 改动会自动进 `code_hash` / `prompt_hash`（`record.py` 已覆盖），不需要额外登记。
> 但它们都是**行为可见**的，所以每次都要 `smoke_orchestrator 18/18` + `--mode replay` + `--mode parity`。
> W5-4 能用 replay/parity 证明"零行为变化"，这正是它排在 W5-5 前面的原因。

### 阶段 0：先把量具立起来（全 $0，不碰 backend）

| ID | 任务 | 改哪里 | 验收判据 |
|---|---|---|---|
| **W5-0** | 环境自检 | — | handoff §9 四条命令全绿：`18/18`、`5/5`、replay `251+15+18`、`db_fingerprint` 93 行 / `19e988e2e6fd9d44`、`88/90` |
| **W5-1** | `eval/verify.py`：**数字可溯源率** | 新建 `eval/verify.py`（纯函数 + CLI） | 在 `d0e21690` 上 `<10s` 产出：每轮 `digits_total / digits_traceable / rate`，按 category 汇总，Top20 不可溯源数字清单 |
| **W5-2** | 同文件加 `--citations`：解析 `[doc#chunk]` | `eval/verify.py` | 在 `d0e21690` 上跑出"引用密度 = 0"（证明现状），并给出 `citation_ok` 判定函数的单元自测 |
| **W5-3** | **锚点片段级区分度体检** | `eval/verify.py --anchors`，产物落 `eval/bench/w5/` | 列出每条 `expect_context_contains` 在期望文档内命中的 chunk_id，标记「命中片段不含任何 `must_contain` 项」= 假绿锚点；把这类用例全数列出 |

**W5-1 的口径（先定死，否则基线不可比）**

1. **数字抽取**：`\d[\d,，]*\.?\d*` + 单位后缀 `%|M|B|K|万|亿`；先做 `norm()`（`eval.case.norm`：NFKC + 去空白 + casefold），再抽。
2. **入分母的门槛**（排除版本号噪音）：带千分位、带单位、或数值 `≥1000` 的才算 `strong_digit`。`V.271`、`Lv.30`、`6 转`、`2026` 记 `weak_digit`，**只报不判**。
3. **命中判定**：`strong_digit` 的字面串出现在本轮任一 `injected_chunk_texts` 里 → 可溯源。**只认完全一致的写法**（handoff §6.4.2）。
4. **BOSS 数值走另一条路**：`retrieve_boss_info` 的 span 里 `structured` 只有 `{"boss_ids":[2]}`，**没有文本、也没有数值**（`chars_count` 之外一律没存）。所以 BOSS 数字的核验**只能查库**：按名取 `boss_info` 行 → 渲染该行的数字集合 → 与答案比对。零成本、可复现，且**现在就能做**，不依赖任何 backend 改动。
5. **对齐防御**：`runner.py:130` 的 `injected_chunk_texts` 是"按 id 过滤后拼接"，理论上与 `injected_chunk_ids` 等长（id 都来自 `_CHUNKS`）。verify 里**显式断言等长**，不等长直接抛错——静默 `zip` 会让所有数字错配到别人的片段上，是最难发现的一种假绿。

**W5-3 判据示例**（用真实数据预期会命中的东西）

```
job-phantom-hexa  锚点「Luck of the Draw」
  命中片段：skill_phantom#83（La Mort Carte 描述）
  期望答案段：skill_phantom#84/#85/#86/#87（HEXA Enhancements）
  → 标记 FAKE_ANCHOR（同文档错片段）
```

### 阶段 1：让引用写得出来（$0 验证 + 1 次样例 $）

| ID | 任务 | 改哪里 | 验收判据 |
|---|---|---|---|
| **W5-4**（backend） | 片段头加 chunk 序号，三条检索工具统一格式 | `retrieval.py:build_knowledge_block.render`；`knowledge.py` 三处 `with_doc_id` 调用 | probe 证明**注入片段集合不变**；`smoke_retrieval 5/5`；`--mode replay` 逐位一致（`251+15+18`）；`--mode parity` 通过 |
| **W5-4s**（backend，可选） | `retrieve_boss_info` 的 `structured` 补上数值（用已有的 `hp_raw` + 关键字段），让 BOSS 核验读录制而非回查当前库 | `backend/tool/tools_impl/boss.py:67-69`；`boss_db.py` 已有 `hp_raw`（`BossRow:42`） | 跑一条 BOSS 样例后，`spans[].detail.tool_call_result.structured` 里能看到数字列表；`smoke_orchestrator 18/18` 不变；`chars_count` 不变（`structured` 不进上下文） |
| **W5-5**（backend） | 提示词加**引用规则** + **交付前自查** | `backend/prompts/system.py` | 3 条样例（1 BOSS 数值 / 1 技能名清单 / 1 多跳）手工看：格式可解析、答案没被撑爆、引用位置自然；`prompt_hash` 变化记录在案 |
| **W5-6** | 样例子集跑一轮，先看格式 | `python -m eval.runner --case … --limit 5` | 引用密度 > 0，`bad_target`（编造的 chunk 号）< 20%；约 **$0.1** |

**W5-4 的目标格式**（三段式，选择题在 §5 决策 3）

```
【片段 3/10｜doc_id: skill_phantom#83｜章节：…】      ← 方案 A：保留 title，每段 +4 字符
【片段 3/10｜skill_phantom#83｜章节：…】              ← 方案 B：用 seq 换掉 title，每段 −28 字符
```

**W5-5 要写进提示词的三句（不多写）**

1. 数值、技能名、条目名、难度名**句末**标出处：`… 12,600,000 [boss_db:扎昆(普通)]`、`… Ace in the Hole [skill_phantom#85]`；
2. 出处必须**逐字取自上一步工具返回内容里的 `doc_id#序号`**，不许自己拼；**写不出出处就不要写这个数字/名字**，改说"知识库未收录"；
3. **交付前自查**：答案里每一个具体名字/数值，是否都能在本次调用返回的片段里逐字找到？找不到就再取一次（`retrieval_in_document`），或如实说明未收录。

> 第 3 句是 W5 真正值钱的一条：它同时是 `patch-271` 的药方（离线已证一次深取就能拿到答案段）和 `phantom` 的照妖镜（会说"我引不出 #84~87 → 我没取到"）。

### 阶段 2：把引用变成指标（全 $0）

| ID | 任务 | 改哪里 | 验收判据 |
|---|---|---|---|
| **W5-7** | `TurnVerdict` 加 `citation_ok / citation_kind / citation_detail` | `eval/metrics.py:judge` | 加字段后 `python -m eval.metrics run_dir/d0e21690` 的**通过率与现在一字不差（88/90）**，只多两行新指标；旧录制可重算（不改 `record.py` 字段） |
| **W5-8** | `render` 加引用两行 + `--show-citations CASE_ID` | `eval/metrics.py` | 报告里能看到 `citation_ok` 与三类失败的**分项计数**，并能逐条打印判定依据 |
| **W5-9** | 用例加 `expect_citations`（先 10 条数值/技能名类） | `eval/case.py`（严格解析，未知字段报错）+ `eval/case/*.jsonl` | `python -m eval.case` 校验通过；`cases_hash` 变化记录在案 |

**W5-7 的判定口径（三类必须分开计数，否则分不清"没标"和"标错"）**

| 类别 | 含义 | 判据 |
|---|---|---|
| `no_citation` | 该标却没标 | 该轮声明 `expect_citations`，但答案里没有任何可解析引用 |
| `bad_target` | 引了不存在的片段 | 引用 id ∉ `injected_chunk_ids`（幻觉 id / 引了没注入的片段） |
| `content_mismatch` | 引了，但片段里没有那个事实 | 引用前那个 token（数字或名字）不在被引片段文本里（`norm` 后比对） |

`citation_ok` 与 `contain_pass` **分列**（handoff §6.4.5），且 **W5 内不进 `passed`**：一进 `passed`，88/90 会在一夜之间变成 ~40/90，会被读成"回归"。等基线稳定，再用独立开关 `--citation-gate` 打开。

### 阶段 3：修取证缺口（两个靶子的真正药方）

| ID | 任务 | 改哪里 | 验收判据 |
|---|---|---|---|
| **W5-10**（backend） | 深取触发规则（提示词）：列举清单/具体数值类问题，若首轮命中段**不含**要列举的条目名 → 必须 `retrieval_in_document(doc_id, [条目名])` 深取一次 | `backend/prompts/system.py`（与 W5-5 同一处改动，合并提交） | 离线 probe：对 `patch-271` 该规则能命中 `#20/#21` |
| **W5-11** | 修正假绿锚点（用例侧） | `eval/case/job_skill.jsonl`：`job-phantom-hexa` 锚点 `Luck of the Draw` → `HEXA Enhancements` 或 HEXA 段的技能名 | `python -m eval.case` 校验：新锚点在 `skill_phantom` 内**只**命中 `#84~87`；`ctx_recall` 对这条用例从此**不再是 1.0 的假绿** |
| **W5-12** | `patch-271-collab-01` 的**问句/断言错位** | `eval/case/patch_note.jsonl` | 问句改为"…联动哪个作品，联动期间有哪些联动任务？"（见 §5 决策 4）；`notes` 写明改的理由 |

> W5-11/W5-12 都是"改断言"。**这是 008 §7 禁止的那类动作，所以必须带证据**：W5-11 的证据是 `#83 vs #84~87` 的片段级命中表，W5-12 的证据是"问句只问作品、断言却要任务名"。文档里要把这两条写清楚，否则就是自欺。

### 阶段 4：一次全量 + 结案（$2）

| ID | 任务 | 验收判据 |
|---|---|---|
| **W5-13** | 全量 run | 通过率 **≥86/90**（与 88/90 比 <3pp 视为噪声）；`citation_ok ≥ 0.9`（在 `expect_citations` 轮上）；**两个靶子至少一个发生变化**（`phantom` 的 ctx 不再假绿 / `patch` 的工具调用次数 >1）。若掉 >3pp：先看逐轮 `+/-` 列表，锁定是不是引用把答案撑爆/多花一轮，再回退 W5-5 的强度（只对数字强制，不对名字强制） |
| **W5-14** | `docs/iterations/010-w5-citation.md` | 六项头（时间/用例集/run/code_hash/prompt_hash/结论）+ 引用分类表 + 与 `d0e21690` 的逐轮翻转列表 |
| **W5-15** | 更新 `docs/handoff-w6.md` | 一屏状态表 + "下一步"可执行 |

---

## 3. 依赖、成本、最小可交付

```
W5-0 → W5-1 ─┬→ W5-2
             ├→ W5-3 ─→ W5-11
             └→ (BOSS 数字核验，可直接出基线；补了 W5-4s 后读录制，否则读当前库)
W5-1 → W5-7 → W5-8 → W5-13
W5-4 → W5-5 → W5-6 → W5-13        ← 唯一的 backend 主线，两步各自独立验证
W5-4s 独立（可选），只影响 BOSS 核验的数据来源
W5-9 需要 W5-7 先定口径
W5-10 与 W5-5 同一处改动（合并提交，避免两次 prompt_hash 变化混在一起）
W5-12 独立，随时可做
```

**成本**：`$0` 占绝大多数；W5-6 子集样例约 **$0.1**；W5-13 全量约 **$2**。合计 **≈$2.1**（`W5-4s` 不额外花钱，搭 W5-6 的样例跑一起看）。

**最小可交付（时间不够时先交这个）**：`W5-0 → W5-1 → W5-3 → W5-7(仅出指标，不进 passed)`。
这四步全部 $0，**一行 backend 都不用碰**，交付的是**量具**：数字可溯源率基线 + 假绿锚点清单 + 引用三分类指标。
W5-4/5 的引用契约留到下次——**但没有量具就直接改提示词，会陷入"改完看总分涨没涨"的老路，而总分是 ±5 的噪声**。

---

## 4. 风险表

| 风险 | 触发迹象 | 处置 |
|---|---|---|
| 引用把答案撑爆，output token ↑ | `tokens_out_per_turn` 显著上升、答案变长 | 只对"数值 + 技能名"强制引用，不对整句强制 |
| 片段头挤掉片段，`ctx_recall` 下降 | W5-4 probe 显示注入集合变少 / replay 计数对不上 | 先改用方案 B（seq 换 title）；仍不够才动 `max_chars_per_tool_call` |
| 模型编 chunk 号（`bad_target` 高） | W5-6 的 `bad_target > 20%` | 退化成只标 `[doc_id]`（handoff §6.4.1 的备选），把 chunk 级留作内部核验 |
| 引用规则让答案变啰嗦，用户体验变差 | 手工看 3 条样例 | 引用放句末、不单独成行；正文不许复述 id 的中文名 |
| `citation_ok` 并进 `passed` 造成"假回归" | 通过率一夜掉 40pp | W5 内**不并入**，只出指标；并入要单独一轮 run 并注明口径变更 |

---

## 5. 需要你拍板的 6 个决策（已给建议，默认按建议执行）

| # | 决策 | 建议 | 理由 |
|---|---|---|---|
| 1 | `citation_ok` 是否进 `passed` | **W5 内不进**，只出指标 | 口径变更与能力变更必须分开计量 |
| 2 | 数字归一（`12.6M` vs `1260万` vs `12,600,000`） | **只认完全一致**，把不一致单列 `mismatch_normalization` 计数 | 先看 W5-1 基线里这类占多少，再决定要不要做归一 |
| 3 | 片段头格式 | 先量 A/B，**优先 B**（`#seq` 换掉 title） | B 每段净省 28 字符，把"加引用"的预算代价变成负的 |
| 4 | `patch-271-collab-01` 怎么处理 | **改问句**（补上"联动期间有哪些联动任务"），不放宽断言 | 改断言是 008 §7 明令的滑坡；这条是问句与断言不一致，不是答案错 |
| 5 | `max_chars_per_tool_call` 6000→6400 | **等 W5-4 probe 说话**，不与引用规则同批改 | 一次一个变量 |
| 6 | BOSS 数值是否补进 `structured`（W5-4s） | **补**，一行 | `boss_db.py:42` 的注释「只进 structured」是既有设计、现在没实现；补上后录制自洽，不受 `db/robot.db` 未提交影响（§7 坑 1） |

---

## 6. 不要做的事（沿用 + W5 新增）

沿用 handoff §6.5：
- 不让 LLM 当裁判判引用是否成立；
- 不为了通过率放宽 `must_contain_any`；
- 没有离线基线不跑全量。

W5 新增四条：
- **不要在 W5-4（片段头）和 W5-5（引用规则）之间夹别的改动** —— 引用可见性是唯一变量，混了就说不清变化来自哪；
- **不要把 `citation_ok` 并进 `passed` 后与 88/90 直接比** —— 口径变了，数字不可比；
- **不要用"总分涨没涨"判断引用规则有没有用** —— 80 轮规模下单轮翻转 ±5 是噪声，看 `citation_ok` 和逐轮翻转；
- **不要只做提示词、不做 W5-1 的基线** —— 没有"现在的答案有多少数字找不到出处"，就永远不知道 W5 改完有没有用。

---

## 7. 交接给下一位的一句话

> 先跑 W5-1：在 `d0e21690` 上量出"数字可溯源率"和"假绿锚点清单"。这两张表会告诉你，W5 要修的是**取证**（两处已经定位：#84~87 没进上下文、`search_knowledge` 一次就能拿回 `#20`），而不是**措辞**。

---

## 12. 执行记录（2026-11-26）

**15 项全部落地。** 实测数字与完整结论见 `docs/iterations/010-w5-citation.md`。

| ID | 状态 | 产物 / 实测 |
|---|---|---|
| W5-0 | ✅ | `smoke_orchestrator 18/18`、`smoke_retrieval 5/5`、replay `251+15+18`、指纹 `93 行 / 19e988e2e6fd9d44`、`88/90` |
| W5-1 | ✅ | `eval/verify.py`；基线：520 个强数字里 **97.9%** 逐字来自注入片段，1.7% 找不到出处（全是缩写/自算，**不是编造**） |
| W5-2 | ✅ | `--citations`；旧录制引用密度 = **0**（90 轮无一条 `[doc#chunk]`） |
| W5-3 | ✅ | `--anchors`：81 条锚点，`FAKE_ANCHOR=1`；带 `--run` 后 `FAKE_GREEN=2`（phantom、ambig-archmage-both） |
| W5-4 | ✅ | 片段头带 `doc_id#序号`（三工具统一）；`replay --ignore-chars`：11/251 丢末位片段，逐条核对 10 条与断言无关、1 条（kaiser#90）有冗余覆盖 |
| W5-4c | ⏭️ 未采用 | 提到 6400 会让 74/251 次**多**注入片段，漂移更大；保持 6000 |
| W5-4s | ✅ | `retrieve_boss_info.structured.numbers` + `rows_by_ids()`（核验旧录制用） |
| W5-5 | ✅ | 引用规则 + 数字照抄 + 交付前自查；`prompt_hash=6221752e56facc3f` |
| W5-6 | ✅ | 样例 `21bfd060`：31 条引用（chunk 30 / boss_db 1），`citation_ok 6/6` |
| W5-7 | ✅ | `citation_ok` 三分类 + `unverified` + 跨轮引用；**不进 `passed`** |
| W5-8 | ✅ | 报告两行 + `python -m eval.metrics --show-citations` |
| W5-9 | ✅ | 10 轮 `expect_citations`（boss_numeric 4 / system 3 / job_skill 1 / patch_note 1 / multi_turn 1） |
| W5-10 | ✅ | 深取规则并入提示词（与 W5-5 同批） |
| W5-11 | ✅ | `job-phantom-hexa` 锚点 → `Boosts Ace in the Hole`；`multi-kinesis-numeric-01` 锚点 → `Psychic Shockwave` |
| W5-12 | ✅ | `patch-271-collab-01` 问句补"联动任务"；**断言未放宽** |
| W5-13 | ✅ | 定版 run **`bench_out/runs/49b93963`：88/90**、`citation_ok 10/10`、数字可溯源率 99.1%、引用 588 条（详见 010 §8） |
| W5-14 | ✅ | `docs/iterations/010-w5-citation.md` |
| W5-15 | ✅ | `docs/handoff-w6.md` |

**过程中新发现（计划里没写的三条）**

1. **DSH 沙箱只允许子进程写 `bench_out/` 与 `.smoke_traces/`**：`eval/`、`docs/`、`run_dir/`、`backend/` 对 Python 只读（ACL 已确认正常，属沙箱策略）。所以录制一律落 `bench_out/runs/`，源码改动走工具侧写入。
2. **`norm()` 必须抹掉 markdown 记号**：加了引用规则后模型开始写 `**Ancient Slate Replica 除外**`，`must_contain` 因此**假失败**。已修，理由写进 `norm` 的 docstring。
3. **两条断言在检查"文档小标题/英文括注"而不是内容**（`multi-flame-scissors-01:t1`、`system-damage-final-01`）：按 008 §7 复核改成内容断言（剪刀/10 次/不可交易；加法+乘法），改后两条都通过。
