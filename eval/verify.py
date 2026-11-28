"""引用与数值的机械核验（纯函数 + CLI，零成本、可反复重算）。

为什么要有这个文件
------------------
`metrics` 现在只能证明"答案里出现了某串字符"（`must_contain_any`）。它证明不了
一件事：**这个数字是哪来的**。于是有两种失败在报告里长得一模一样：

  - 模型从证据里算出来/抄出来的（好）；
  - 模型凭记忆编的（坏）。

W5 要做的是把"证据 → 答案"这条链变成**可机械核验**的。本模块提供三样东西，
全部离线、零 LLM 调用：

    1. 数字可溯源率：答案里每个**需要溯源**的数字，在本轮注入的证据里能不能找到；
    2. 引用核验：答案里的 `[doc_id#chunk]` / `[boss_db:名称]` 是否指向**真的进了
       上下文**的证据，且被引片段里确实有那句话；
    3. 锚点体检：用例的 `expect_context_contains` 锚点，在**片段级**是否还有区分度。

第 3 点不是"顺手加的功能"：W5 开工时量出 `job-phantom-hexa` 的 `ctx_recall=1.0`
是假绿 —— 锚点 `Luck of the Draw` 命中的是 `skill_phantom#83`（La Mort Carte 的
描述），而答案所在的 `#84~87` 一段都没进上下文。**锚点在同文档的错片段命中**是
`anchor_report`（只算文档域）看不见的一类假绿。

三个口径（刻意选保守的，改口径要改这一节，不要改实现）
------------------------------------------------------
- **强数字**才进分母：带单位（`%`/`M`/`B`/`K`/`万`/`亿`/`千`）、带千分位、或数值 ≥1000。
  等级（`Lv.30`）、版本号（`V.271`）、年份（`1900~2100`）算**弱数字**，只报不判。
- **只认完全一致的写法**（`12,600,000` 对 `12,600,000`）。写法不同但数值相等
  （`12.6M` vs `12600000`）单独记 `normalized`，**不算**可溯源 —— 先量出这类占多少，
  再决定要不要做归一（W5 计划 §5 决策 2）。
- **BOSS 数值没有 chunk**，它的证据是 `boss_info` 里的行：`[boss_db:名称]`。

三个入口
--------
    python -m eval.verify run_dir/d0e21690              # 数字可溯源率
    python -m eval.verify run_dir/d0e21690 --citations  # 引用密度 + 分类判定
    python -m eval.verify --anchors                     # 锚点片段级体检（不需要录制）
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from backend.knowledge.numeric import numeric_tokens, numeric_value

from eval.case import Case, cases_hash, load_cases, norm
from eval.record import CaseRecord, RunRecord, TurnRecord, load_run

# ---------------------------------------------------------------------------
# 一、数字：算不算"强"，能不能溯源
# ---------------------------------------------------------------------------

_UNIT_SUFFIXES = ("%", "K", "k", "M", "m", "B", "b", "T", "t", "Q", "q", "万", "亿", "千")


def is_strong_digit(token: str) -> bool:
    """该数字是否"需要溯源"。

    门槛的作用是**把噪音挡在分母外**：`Lv.30`、`6 转`、`V.271`、`2026 年` 这类
    数字在答案里满地都是，却几乎没有"出处"可言。把它们算进分母只会让可溯源率
    变成一个由版本号数量决定的数。
    """
    if not token:
        return False
    if token.endswith(_UNIT_SUFFIXES):
        return True
    if "," in token or "，" in token:
        return True
    value = numeric_value(token)
    if value is None:
        return False
    if 1900 <= value <= 2100:      # 年份：不溯源
        return False
    return value >= 1000


@dataclass
class DigitHit:
    token: str
    case_id: str
    turn_idx: int
    category: str
    outcome: str        # exact | normalized | missing


@dataclass
class TurnEvidence:
    """本轮**真的进了模型上下文**的证据。"""

    chunk_ids: list[str] = field(default_factory=list)
    chunk_texts: dict[str, str] = field(default_factory=dict)   # chunk_id -> 原文
    boss_numbers: list[str] = field(default_factory=list)        # 工具这次给出的数字
    boss_ids: list[int] = field(default_factory=list)
    # 多轮用例：前面几轮的片段仍然在对话历史里，模型引它是**对的**。
    # 把"本轮检索到的"和"前面轮次已经到手的"分开记，引用判定才不会把跨轮引用
    # 误报成 bad_target（多轮场景下那是最容易出现的一类假阳性）。
    prior_ids: set[str] = field(default_factory=set)

    def with_prior(self, priors: list["TurnEvidence"]) -> "TurnEvidence":
        """把前几轮的证据并入（不改原对象）。"""
        merged = TurnEvidence(
            chunk_ids=list(self.chunk_ids),
            chunk_texts=dict(self.chunk_texts),
            boss_numbers=list(self.boss_numbers),
            boss_ids=list(self.boss_ids),
            prior_ids=set(self.prior_ids),
        )
        for ev in priors:
            for cid, text in ev.chunk_texts.items():
                if cid not in merged.chunk_texts:
                    merged.chunk_texts[cid] = text
                    merged.prior_ids.add(cid)
        return merged


def build_evidence(turn: TurnRecord) -> TurnEvidence:
    """从一轮录制里取出证据集合。

    对齐防御：`runner` 写的是"按 id 过滤后拼接"的文本列表，理论上与 id 列表等长
    （id 都来自检索索引）。**不等长就直接报错** —— 静默 `zip` 会把每个数字错配到
    别人的片段上，产出的是"看起来正常"的假绿，这是最难发现的一类错。
    """
    ids = list(turn.injected_chunk_ids or [])
    texts = list(turn.injected_chunk_texts or [])
    if len(ids) != len(texts):
        raise ValueError(
            f"{turn.request_id or '?'}: injected_chunk_ids({len(ids)}) 与 "
            f"injected_chunk_texts({len(texts)}) 长度不一致，无法安全对齐"
        )

    ev = TurnEvidence(chunk_ids=ids, chunk_texts=dict(zip(ids, texts)))

    for span in turn.spans or []:
        detail = span.get("detail") or {}
        res = detail.get("tool_call_result") or {}
        req = detail.get("tool_call_request") or {}
        if req.get("name") != "retrieve_boss_info":
            continue
        structured = res.get("structured") or {}
        nums = structured.get("numbers") or []
        if nums:
            ev.boss_numbers.extend(nums)
        else:
            # 旧录制（W5 之前）的 structured 里只有 boss_ids，没有 numbers。
            # 从 id 回到数值，让基线也能算，而不是把 BOSS 类整片记成"不可溯源"。
            from backend.knowledge.boss_db import build_boss_info_chunk, rows_by_ids

            for row in rows_by_ids(structured.get("boss_ids") or []):
                ev.boss_numbers.extend(numeric_tokens(build_boss_info_chunk(row)[0]))
        ev.boss_ids.extend(structured.get("boss_ids") or [])

    return ev


def trace_digits(run: RunRecord) -> tuple[list[DigitHit], int]:
    """逐轮把答案里的强数字对上证据。返回 (全部命中记录, 弱数字个数)。"""
    hits: list[DigitHit] = []
    weak = 0

    for case in run.cases:
        snapshot = case.case
        category = snapshot.get("category", "")
        prior: list[TurnEvidence] = []
        for turn in case.turns:
            ev = build_evidence(turn)
            # 多轮：前面轮次的片段仍在对话历史里，答案引用它们是合法的。
            # 不累计的话，第 2 轮引用第 1 轮片段里的数字会被记成"找不到出处" ——
            # 一个把多轮用例整体拉低、却与模型行为无关的假阴性。
            if prior:
                ev = ev.with_prior(prior)
            prior.append(build_evidence(turn))
            sources = list(ev.chunk_texts.values()) + ev.boss_numbers
            # 证据侧：规范化后的**全文**（子串搜索用）+ 出现过的数值（写法不同的比对用）。
            # 早先这里写成"整段文本的集合成员判断"，等于问「这段文本是否恰好等于那个数字」，
            # 结果所有数字都被判成"找不到出处"——一个把基线彻底带偏、却完全不报错的 bug。
            source_norms = [norm(t) for t in sources if t]
            source_values = {
                v
                for v in (numeric_value(tok) for t in sources for tok in numeric_tokens(t))
                if v is not None
            }

            # 弱数字要计数（报告里给一行），但**不进**分母
            answer_norm = norm(turn.answer or "")
            for tok in numeric_tokens(turn.answer or ""):
                if not is_strong_digit(tok):
                    weak += 1
                    continue
                if norm(tok) in answer_norm and any(norm(tok) in s for s in source_norms):
                    outcome = "exact"
                elif numeric_value(tok) is not None and numeric_value(tok) in source_values:
                    outcome = "normalized"
                else:
                    outcome = "missing"
                hits.append(
                    DigitHit(
                        token=tok,
                        case_id=snapshot.get("id", ""),
                        turn_idx=turn.turn_idx,
                        category=category,
                        outcome=outcome,
                    )
                )
    return hits, weak


# ---------------------------------------------------------------------------
# 二、引用：解析 + 判定
# ---------------------------------------------------------------------------

# 引用格式：`[skill_phantom#83]` / `【skill_phantom#83】`。
# 只认"doc_id#序号"：doc_id 里允许 `_ - .`（如 `skill_arch-mage-fire-poison-#36`）。
_CITE_CHUNK = re.compile(r"[\[【]\s*([A-Za-z0-9][A-Za-z0-9._\-]*#\d+)\s*[\]】]")
_CITE_BOSS = re.compile(r"[\[【]\s*boss_db\s*[:：]\s*([^\]】]+?)\s*[\]】]")


@dataclass
class Citation:
    kind: str          # "chunk" | "boss_db"
    target: str        # "skill_phantom#83" | "扎昆(普通)"
    raw: str
    start: int
    end: int


def parse_citations(answer: str) -> list[Citation]:
    """按出现位置解析引用。同一位置只算一次（不会因为两种正则都匹配而重复计数）。"""
    found: list[Citation] = []
    for m in _CITE_CHUNK.finditer(answer or ""):
        found.append(Citation("chunk", m.group(1), m.group(0), m.start(), m.end()))
    for m in _CITE_BOSS.finditer(answer or ""):
        found.append(Citation("boss_db", m.group(1).strip(), m.group(0), m.start(), m.end()))
    found.sort(key=lambda c: c.start)
    return found


@dataclass
class CitationResult:
    kind: str               # ok | no_citation | bad_target | content_mismatch | not_expected
    total: int = 0
    chunk_cites: int = 0
    boss_cites: int = 0
    prior_cites: int = 0    # 引用了**前面轮次**已注入的片段（合法，单独计数）
    unverified: int = 0     # 纯散文断言：没有可机械核对的原子，不判失败也不判通过
    issues: list[str] = field(default_factory=list)


# 散文比对前要抹掉的 markdown 记号：`**重点**` / `` `id` `` / `# 标题`。
# 不抹掉的话，"活动进度**账号共享**" 与答案里的 "活动进度账号共享" 不相等，
# 每一条带强调的引用都会被判成 content_mismatch —— 一个纯噪声的假阳性来源。
_MD_MARKS = re.compile(r"[*`#>]+")
# 中文列举收尾词：答案写 "… Mille Aiguilles Boost 等 [skill_phantom#88]"，
# 片段里是 "Mille Aiguilles Boost"。这是同一件事，不该判失败。
_LIST_PARTICLES = ("等等", "等", "项", "类")


def _norm_prose(text: str) -> str:
    return norm(_MD_MARKS.sub("", text or ""))


def _strip_particles(text: str) -> str:
    s = (text or "").strip()
    for p in _LIST_PARTICLES:
        if s.endswith(p) and len(s) > len(p) + 1:
            return s[: -len(p)].strip()
    return s


_TRAILING_CLAIM = re.compile(r"([0-9A-Za-z\u4e00-\u9fff][0-9A-Za-z\u4e00-\u9fff'’\-\. ]{1,40})\s*$")

# "原子"断言：能被机械核对的**最小事实单位**，正好对应提示词里要求标出处的那几类：
#   数字（强数字） / 英文名（技能名、节点名：`Ace in the Hole`） /
#   加粗或引号里的中文术语（条目名、难度名）。
# 为什么不用整句：模型会把原文**改写**成通顺的句子（"并有极稀有概率达到最高档" vs
# 原文"有机率出现…极稀有档"）。要求整句逐字出现，等于把"改写"判成"编造"——
# 那是把核验器变成一个只会报假阳性的东西。散文类断言记 `unverified`，不判失败。
_ATOM_LATIN = re.compile(r"([A-Za-z][A-Za-z'’\-]*(?:\s+[A-Za-z][A-Za-z'’\-]*)+)")
_ATOM_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ATOM_QUOTE = re.compile(r"[「『“\"]([^「」『』“”\"\n]{2,30})[」』”\"]")


def _claims(prefix: str) -> tuple[list[str], list[str], list[str]]:
    """从引用前的那一段里取出 (强数字, 硬原子, 软原子)。

    硬原子 = **多词**拉丁短语（`Ace in the Hole`、`Final Damage`、`Ancient Slate Replica`）。
    在这个语料里这就是"技能名/系统名/条目名"的形态，且模型是照抄的，找不到就是引错了。

    刻意**不**把单个拉丁词（`HP`/`MVP`/`Superior`）当硬原子，也不把中文短名当硬原子：
      - 单词太泛，`Superior` 出现在半个文档里，逐字比对证明不了什么；
      - 中文同义替换太常见（文档"加法"、答案"加算"，问句本身也用"加算"），
        硬判只会制造假阳性 —— 这类记 `unverified`，只统计不判失败。

    这个取舍是有代价的：**纯散文引用无法被机械核验**。所以报告里必须同时给出
    `unverified` 的条数，否则"citation_ok 很高"会被读成"引用全都被验过了"。
    """
    digits = [t for t in numeric_tokens(prefix) if is_strong_digit(t)]
    hard: list[str] = []
    soft: list[str] = []
    for m in _ATOM_LATIN.finditer(prefix):
        atom = _strip_particles(m.group(1).strip(" \t\u3000，,。.、：:"))
        if atom and atom not in hard:
            hard.append(atom)
    for pat in (_ATOM_BOLD, _ATOM_QUOTE):
        for m in pat.finditer(prefix):
            span = m.group(1).strip(" \t\u3000，,。.、：:")
            if re.search(r"[A-Za-z]", span):
                continue          # 里面的拉丁短语已由上面那条覆盖
            if span and len(norm(span)) <= 8 and span not in soft:
                soft.append(span)
    return digits, hard, soft


def _line_prefix(answer: str, start: int, floor: int = 0) -> str:
    """引用所在那一行、引用之前、且**在上一个引用之后**的文本（最多 160 字符）。

    两个边界都是必需的：
      - 只看同一行（跨行取会把上一段的数字拉进来）；
      - 从上一个引用结束处开始（同一行有两个引用时，后一个会"借"走前一句的数字 ——
        实测把 `HEXA Tempest … 746% [skill_phantom#77]；…[skill_phantom#82]`
        里的 746% 算到了 #82 头上）。
    """
    line_start = answer.rfind("\n", 0, start) + 1
    lo = max(line_start, floor, start - 160)
    return answer[lo:start]


def _trailing_name(prefix: str) -> str:
    """取引用前面那个"名字"（`… Ace in the Hole [skill_phantom#85]` → `Ace in the Hole`）。"""
    p = prefix.rstrip(" \t\u3000*|>—–-")
    m = _TRAILING_CLAIM.search(p)
    if not m:
        return ""
    return m.group(1).strip(" \t\u3000：:（）()[]【】，,。.、")


def _digit_ok(token: str, text_norm: str) -> bool:
    return norm(token) in text_norm

def check_citations(
    answer: str, expect_citations: bool, evidence: TurnEvidence
) -> CitationResult:
    """核验一轮答案里的引用。

    三类失败**分开报**，因为它们指向完全不同的原因：
      - `bad_target`      引了不存在的/没进上下文的片段 → 模型在编 id，或证据没到手；
      - `content_mismatch` 片段有效，但那句话不在里面 → 引错位置 / 张冠李戴；
      - `no_citation`     该标出处却一条都没有 → 契约没被执行。
    归到一个布尔值里，就分不清"没标"和"标错"了（W5 计划 §2 W5-7）。
    """
    citations = parse_citations(answer)
    res = CitationResult(kind="ok", total=len(citations))
    # 引用密度与"考不考"是两件事：条数永远统计（报告里的引用密度），
    # 分类只在用例声明了 expect_citations 的轮上做。
    res.chunk_cites = sum(1 for c in citations if c.kind == "chunk")
    res.boss_cites = sum(1 for c in citations if c.kind == "boss_db")
    # **分母由用例声明决定，不由模型行为决定**：没声明 expect_citations 的轮，
    # 即使模型自发标了引用，也只统计条数（引用密度），不参与通过率。
    # 否则"模型标得越多、分母越大"，citation_ok 会变成模型行为而非用例集的函数
    # —— 全量 run 里它一度显示 n=83（实际只声明了 10 轮）。
    if not expect_citations:
        res.kind = "not_expected"
        return res
    if not citations:
        res.kind = "no_citation"
        res.issues.append("该轮声明 expect_citations，但答案里没有可解析的引用")
        return res

    bad: list[str] = []
    mismatch: list[str] = []
    prev_end = 0

    for c in citations:
        prefix = _line_prefix(answer, c.start, floor=prev_end)
        prev_end = c.end
        digits, hard_atoms, soft_atoms = _claims(prefix)

        if c.kind == "chunk":
            text = evidence.chunk_texts.get(c.target)
            if text is None:
                # 区分"知识库里有、但这次没进上下文"与"这个 id 根本不存在"：
                # 前者是取证不足，后者是幻觉 id，修法完全不同。
                from backend.knowledge.retrieval import get_chunk_text

                exists = get_chunk_text(c.target) is not None
                bad.append(
                    f"{c.raw} {'存在于知识库但未进本轮上下文' if exists else '是不存在的 chunk_id'}"
                )
                continue
            if c.target in evidence.prior_ids:
                res.prior_cites += 1   # 跨轮引用：前面轮次注入过，合法
            text_norm = _norm_prose(text)
            if digits:
                miss = [t for t in digits if not _digit_ok(t, text_norm)]
                if miss:
                    mismatch.append(f"{c.raw} 中找不到数字 {miss}")
            elif hard_atoms:
                if not any(_norm_prose(a) in text_norm for a in hard_atoms):
                    mismatch.append(f"{c.raw} 中找不到 {hard_atoms[:3]}")
            else:
                # 只剩中文改写/散文：中文同义替换太常见（文档"加法"、答案"加算"），
                # 逐字比对只会制造假阳性 —— 计数，不判失败。
                res.unverified += 1
        else:
            from backend.knowledge.boss_db import build_boss_info_chunk, retrieve_boss_info

            rows, _candidate = retrieve_boss_info(c.target)
            if not rows:
                bad.append(f"{c.raw} 在 boss_info 里查不到这个名称")
                continue
            numbers = []
            for row in rows:
                numbers.extend(numeric_tokens(build_boss_info_chunk(row)[0]))
            num_norm = {norm(t) for t in numbers}
            if not digits:
                res.unverified += 1
                continue
            miss = [t for t in digits if norm(t) not in num_norm]
            if miss:
                mismatch.append(f"{c.raw} 的该行数值里没有 {miss}")

    if bad:
        res.kind = "bad_target"
        res.issues.extend(bad)
    elif mismatch:
        res.kind = "content_mismatch"
        res.issues.extend(mismatch)
    return res


# ---------------------------------------------------------------------------
# 三、锚点体检（片段级区分度）
# ---------------------------------------------------------------------------

_CHUNK_DOMAIN: dict[str, list[tuple[str, str]]] | None = None


def chunk_domain_by_doc(force: bool = False) -> dict[str, list[tuple[str, str]]]:
    """doc_id -> [(chunk_id, 规范化文本)]。

    与 `eval.case.build_chunk_domain` 的区别只有一个：那边把整篇拼起来（够用来判
    "文档里有没有这个串"），这里保留**片段边界**——W5 要判的正是"命中的是不是
    同一片段"。
    """
    global _CHUNK_DOMAIN
    if _CHUNK_DOMAIN is not None and not force:
        return _CHUNK_DOMAIN

    from backend.config import settings
    from backend.knowledge.knowledge import KNOWLEDGE_CATALOG, get_knowledge
    from backend.knowledge.retrieval import split_document

    domain: dict[str, list[tuple[str, str]]] = {}
    for doc_id, info in KNOWLEDGE_CATALOG.items():
        chunks = split_document(
            get_knowledge(doc_id) or "", doc_id, info["title"],
            min_chars=settings.chunk_min_chars,
            max_chars=settings.chunk_max_chars,
        )
        domain[doc_id] = [(c.chunk_id, norm(c.text)) for c in chunks]
    _CHUNK_DOMAIN = domain
    return domain


@dataclass
class AnchorVerdict:
    case_id: str
    turn_idx: int
    anchor: str
    hit_chunks: list[str]
    answer_chunks: list[str]
    verdict: str            # OK | FAKE_ANCHOR | NO_ANSWER_CHUNKS | UNREACHABLE
    leaked_to: list[str] = field(default_factory=list)
    # 排除锚点自身后的答案片段：运行期假绿用这一份判（见 audit_anchors 的注释）
    answer_chunks_excl: list[str] = field(default_factory=list)
    # —— 只在给了录制时填：把问题从"文档域"推进到"这一轮实际注入了什么" ——
    # 文档域判不出来的假绿，靠这两项才看得见：锚点片段进了上下文（ctx_recall 记 1.0），
    # 但**答案所在的片段**一段都没进。`job-phantom-hexa` 就是这样：
    # 锚点 `Luck of the Draw` 命中的 `skill_phantom#83` 进了，#84~87 没进。
    anchor_injected: bool | None = None
    answer_injected: bool | None = None
    hit_injected: list[str] = field(default_factory=list)   # 命中片段里**实际注入**了哪些
    run_verdict: str = ""   # FAKE_GREEN | OK | (空 = 没给录制)


def audit_anchors(cases: list[Case], run: RunRecord | None = None) -> list[AnchorVerdict]:
    """逐条锚点问三件事：命中哪些片段、答案在哪些片段、两者相交吗。

    `FAKE_ANCHOR` 的定义：锚点在本轮期望文档里**能命中**（所以 `ctx_recall` 会给
    1.0），但它命中的片段里**没有任何一个**含有本轮的 `must_contain*` 项 ——
    也就是说"锚点命中了"完全不意味着"答案的证据到了"。

    给了 `run` 时再看一步：这一轮**实际注入**的片段里，有没有锚点片段、有没有答案
    片段。两者都有才叫"这一轮的 1.0 是真的"；只有锚点、没有答案 → `FAKE_GREEN`。
    """
    domain = chunk_domain_by_doc()

    injected: dict[tuple[str, int], set[str]] = {}
    if run is not None:
        for case in run.cases:
            cid = case.case.get("id", "")
            for turn in case.turns:
                injected[(cid, turn.turn_idx)] = set(turn.injected_chunk_ids or [])

    out: list[AnchorVerdict] = []

    for case in cases:
        for i, turn in enumerate(case.turns):
            anchors = turn.expect_context_contains
            if not anchors:
                continue
            allowed = sorted(set(turn.expect_doc_ids) | set(turn.expect_doc_ids_any))
            if not allowed:
                continue

            for anchor in anchors:
                a = norm(anchor)
                # 两份"答案片段"名单，用途不同，不能合并：
                #   incl —— 含锚点自身，用于**用例质量**判定（域内可达性）；
                #   excl —— 排除锚点自身，用于**运行期假绿**判定。
                # 为什么必须排除：当锚点与某个 must_contain_any 项是同一串时
                # （`Luck of the Draw` 就是），包含它的那一刻，"答案片段"的定义就恒真了——
                # 命中的片段必然也算答案片段，于是"锚点到了、答案没到"永远报不出来。
                # 而用例质量那一层不能排除：锚点常常是"这篇文档/章节对不对"的标记，
                # 与答案所在的片段本来就可以不同，排除了会把 25 条正常锚点误判成假绿。
                all_expects = [norm(s) for s in (turn.must_contain + turn.must_contain_any) if s]
                answer_chunks = [
                    cid
                    for doc in allowed
                    for cid, text in domain.get(doc, [])
                    if any(e in text for e in all_expects)
                ] if all_expects else []
                excl_expects = [e for e in all_expects if e != a]
                answer_chunks_excl = [
                    cid
                    for doc in allowed
                    for cid, text in domain.get(doc, [])
                    if any(e in text for e in excl_expects)
                ] if excl_expects else []

                hit_chunks, leaked = [], []
                for doc, chunks in domain.items():
                    for cid, text in chunks:
                        if a and a in text:
                            (hit_chunks if doc in allowed else leaked).append(cid)

                if not hit_chunks:
                    verdict = "UNREACHABLE"
                elif not answer_chunks:
                    verdict = "NO_ANSWER_CHUNKS"   # 该轮没写 must_contain*，判不了
                elif set(hit_chunks) & set(answer_chunks):
                    verdict = "OK"
                else:
                    verdict = "FAKE_ANCHOR"

                v = AnchorVerdict(
                    case_id=case.id, turn_idx=i, anchor=anchor,
                    hit_chunks=hit_chunks, answer_chunks=answer_chunks,
                    answer_chunks_excl=answer_chunks_excl,
                    verdict=verdict, leaked_to=leaked,
                )

                got = injected.get((case.id, i))
                if got is not None:
                    v.hit_injected = [c for c in hit_chunks if c in got]
                    v.anchor_injected = bool(v.hit_injected)
                    v.answer_injected = bool(set(answer_chunks_excl) & got) if answer_chunks_excl else None
                    if v.anchor_injected and v.answer_injected is False:
                        v.run_verdict = "FAKE_GREEN"
                    elif v.anchor_injected:
                        v.run_verdict = "OK"

                out.append(v)
    return out


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def _pct(a: float | None) -> str:
    return "  -  " if a is None else f"{a * 100:5.1f}%"


def report_digits(run: RunRecord, hits: list[DigitHit], weak: int) -> str:
    total = len(hits)
    exact = sum(1 for h in hits if h.outcome == "exact")
    normed = sum(1 for h in hits if h.outcome == "normalized")
    missing = sum(1 for h in hits if h.outcome == "missing")

    lines = ["=" * 74]
    lines.append(f"数字可溯源率   run={run.run_id}  强数字={total}  弱数字={weak}（不进分母）")
    lines.append("=" * 74)
    if not total:
        lines.append("（答案里没有需要溯源的强数字）")
        return "\n".join(lines)

    lines.append(f"  精确命中（字面一致）      {exact:4d}  {_pct(exact / total)}")
    lines.append(f"  仅数值等价（写法不同）    {normed:4d}  {_pct(normed / total)}   ← 未做归一，不计入上方")
    lines.append(f"  找不到出处                {missing:4d}  {_pct(missing / total)}")

    by_cat: dict[str, list[DigitHit]] = {}
    for h in hits:
        by_cat.setdefault(h.category or "(未分类)", []).append(h)
    lines.append("")
    lines.append(f"  {'category':<22}{'强数字':>8}{'精确':>8}{'等价':>8}{'缺失':>8}{'可溯源':>9}")
    for cat, items in sorted(by_cat.items()):
        n = len(items)
        e = sum(1 for h in items if h.outcome == "exact")
        m = sum(1 for h in items if h.outcome == "normalized")
        miss = sum(1 for h in items if h.outcome == "missing")
        lines.append(
            f"  {cat:<22}{n:>8}{e:>8}{m:>8}{miss:>8}{_pct(e / n) if n else '  -  ':>9}"
        )

    miss_hits = [h for h in hits if h.outcome == "missing"]
    if miss_hits:
        counts: dict[str, int] = {}
        where: dict[str, str] = {}
        for h in miss_hits:
            counts[h.token] = counts.get(h.token, 0) + 1
            where.setdefault(h.token, f"{h.case_id}:t{h.turn_idx}")
        lines.append("")
        lines.append("  找不到出处的数字 Top 10（先看这些是不是真有证据）")
        for token, cnt in sorted(counts.items(), key=lambda kv: -kv[1])[:10]:
            lines.append(f"    {token:<16} x{cnt:<3} 例：{where[token]}")

    norm_hits = [h for h in hits if h.outcome == "normalized"]
    if norm_hits:
        lines.append("")
        lines.append("  写法不同的 5 个例子（决定要不要做数字归一）")
        for h in norm_hits[:5]:
            lines.append(f"    {h.token:<16} {h.case_id}:t{h.turn_idx}")
    return "\n".join(lines)


def report_citations(run: RunRecord, results: list[tuple[str, int, CitationResult]]) -> str:
    turns = len(results)
    with_cite = [r for r in results if r[2].total]
    expected = [r for r in results if r[2].kind != "not_expected"]
    ok = sum(1 for r in expected if r[2].kind == "ok")
    kinds: dict[str, int] = {}
    for r in expected:
        kinds[r[2].kind] = kinds.get(r[2].kind, 0) + 1

    lines = ["=" * 74]
    lines.append(f"引用核验   run={run.run_id}  轮数={turns}  带引用轮={len(with_cite)}")
    lines.append("=" * 74)
    total_cites = sum(r[2].total for r in results)
    chunk_c = sum(r[2].chunk_cites for r in results)
    boss_c = sum(r[2].boss_cites for r in results)
    lines.append(f"  引用条数 {total_cites}（chunk {chunk_c} / boss_db {boss_c}）")
    if not expected:
        lines.append("  用例集里还没有声明 expect_citations 的轮：只报引用密度，不判通过。")
        return "\n".join(lines)

    lines.append(f"  citation_ok（声明了 expect_citations 的轮）  {_pct(ok / len(expected))}  ({ok}/{len(expected)})")
    unverified = sum(r[2].unverified for r in expected)
    if unverified:
        # 必须一起报：纯散文引用逐字比对不了，只能计数。
        # 只报 citation_ok 会让"100%"被读成"每条引用都验过了"。
        lines.append(f"  其中 {unverified} 条引用是纯散文（无数字/无多词英文名），只计数、未参与判定")
    lines.append("  失败分类：" + "  ".join(f"{k}={v}" for k, v in sorted(kinds.items()) if k != "ok"))
    bad = [r for r in expected if r[2].kind != "ok"]
    if bad:
        lines.append("")
        lines.append("  未通过的轮（最多 10 条，附第一条原因）")
        for case_id, turn_idx, res in bad[:10]:
            reason = res.issues[0] if res.issues else res.kind
            lines.append(f"    {res.kind:<17} {case_id}:t{turn_idx}  {reason}")
    return "\n".join(lines)


def report_anchors(verdicts: list[AnchorVerdict]) -> str:
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.verdict] = counts.get(v.verdict, 0) + 1
    lines = ["=" * 74]
    lines.append(f"锚点片段级体检   锚点 {len(verdicts)} 条")
    lines.append("=" * 74)
    lines.append("  " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    fake = [v for v in verdicts if v.verdict == "FAKE_ANCHOR"]
    if fake:
        lines.append("")
        lines.append("  假绿锚点（命中片段里没有任何 must_contain 项 → ctx_recall 会给 1.0 但证据没到）")
        for v in fake:
            lines.append(f"    {v.case_id}:t{v.turn_idx}  锚点={v.anchor!r}")
            lines.append(f"      命中: {v.hit_chunks[:3]}")
            lines.append(f"      答案: {v.answer_chunks[:3]}")
    fake_green = [v for v in verdicts if v.run_verdict == "FAKE_GREEN"]
    if fake_green:
        lines.append("")
        lines.append("  运行期假绿（锚点片段进了上下文、答案片段没进 → 这一轮的 ctx_recall 不可信）")
        for v in fake_green:
            lines.append(f"    {v.case_id}:t{v.turn_idx}  锚点={v.anchor!r}  ctx_recall 会被记成 1.0")
            lines.append(f"      锚点片段（已注入）: {v.hit_injected[:3]}")
            lines.append(f"      答案片段（未注入）: {v.answer_chunks_excl[:3]}")
    weak_doc = [v for v in verdicts if v.leaked_to]
    if weak_doc:
        lines.append("")
        lines.append("  跨文档泄漏（锚点在别的文档里也出现 → 通过了也不能证明证据来自期望文档）")
        for v in weak_doc[:10]:
            lines.append(f"    {v.case_id}:t{v.turn_idx}  锚点={v.anchor!r}  泄漏到 {len(v.leaked_to)} 篇")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.verify",
        description="引用与数值的机械核验（离线、零成本）。",
    )
    p.add_argument("run", nargs="?", help="录制目录或 run.json（--anchors 时不需要）")
    p.add_argument("--citations", action="store_true", help="核验答案里的引用，而不是数字溯源")
    p.add_argument("--anchors", action="store_true", help="锚点片段级体检（读用例集，不需要录制）")
    p.add_argument("--show", default=None, metavar="CASE_ID", help="只打印该用例的逐轮明细")
    p.add_argument("--json", default=None, metavar="PATH", help="另存一份 JSON 结果")
    return p


def _show_case_digits(run: RunRecord, case_id: str) -> str:
    out = []
    for case in run.cases:
        if case.case.get("id") != case_id:
            continue
        for turn in case.turns:
            ev = build_evidence(turn)
            out.append(f"--- {case_id} turn{turn.turn_idx} ---")
            out.append(f"Q: {turn.query}")
            out.append(f"注入片段 {len(ev.chunk_ids)} 段 / BOSS 数字 {len(ev.boss_numbers)} 个")
            sources = list(ev.chunk_texts.values()) + ev.boss_numbers
            source_norms = [norm(t) for t in sources if t]
            for tok in numeric_tokens(turn.answer or ""):
                if not is_strong_digit(tok):
                    continue
                outcome = "exact" if any(norm(tok) in s for s in source_norms) else "missing"
                out.append(f"  {tok:<16} {outcome}")
            for c in parse_citations(turn.answer or ""):
                out.append(f"  cite {c.kind:<8} {c.target}")
    return "\n".join(out) or f"（录制里没有 {case_id}）"


def main(argv: list[str] | None = None) -> int:
    args = _arg_parser().parse_args(argv)

    if args.anchors:
        cases = load_cases()
        run = load_run(args.run) if args.run else None
        verdicts = audit_anchors(cases, run=run)
        if args.show:
            verdicts = [v for v in verdicts if v.case_id == args.show]
        print(report_anchors(verdicts))
        if args.json:
            payload = {
                "cases_hash": cases_hash(cases),
                "run_id": run.run_id if run else None,
                "anchors": [
                    {
                        "case_id": v.case_id, "turn_idx": v.turn_idx, "anchor": v.anchor,
                        "verdict": v.verdict, "run_verdict": v.run_verdict,
                        "hit_chunks": v.hit_chunks,
                        "answer_chunks": v.answer_chunks, "leaked_to": v.leaked_to,
                    }
                    for v in verdicts
                ],
            }
            p = Path(args.json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[verify] 产物：{p}")
        return 0

    if not args.run:
        print("用法: python -m eval.verify <run 目录> [--citations] [--show CASE_ID] [--json PATH]")
        print("      python -m eval.verify --anchors")
        return 2

    run = load_run(args.run)

    if args.show:
        print(_show_case_digits(run, args.show))
        return 0

    if args.citations:
        results: list[tuple[str, int, CitationResult]] = []
        for case in run.cases:
            snapshot = case.case
            turns_expect = snapshot.get("turns") or []
            prior: list = []
            for turn in case.turns:
                expect = turns_expect[turn.turn_idx] if turn.turn_idx < len(turns_expect) else {}
                ev = build_evidence(turn)
                if prior:
                    ev = ev.with_prior(prior)
                res = check_citations(
                    turn.answer or "",
                    bool(expect.get("expect_citations")),
                    ev,
                )
                results.append((snapshot.get("id", ""), turn.turn_idx, res))
                prior.append(build_evidence(turn))
        print(report_citations(run, results))
        if args.json:
            payload = {
                "run_id": run.run_id,
                "turns": [
                    {
                        "case_id": cid, "turn_idx": tidx, "kind": r.kind,
                        "total": r.total, "chunk_cites": r.chunk_cites,
                        "boss_cites": r.boss_cites, "issues": r.issues,
                    }
                    for cid, tidx, r in results
                ],
            }
            p = Path(args.json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n[verify] 产物：{p}")
        return 0

    hits, weak = trace_digits(run)
    print(report_digits(run, hits, weak))
    if args.json:
        by_cat: dict[str, dict[str, int]] = {}
        for h in hits:
            d = by_cat.setdefault(h.category or "(未分类)", {})
            d[h.outcome] = d.get(h.outcome, 0) + 1
        payload = {
            "run_id": run.run_id,
            "strong_total": len(hits),
            "weak_total": weak,
            "by_category": by_cat,
            "missing": [h.token for h in hits if h.outcome == "missing"],
            "normalized": [h.token for h in hits if h.outcome == "normalized"],
        }
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[verify] 产物：{p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
