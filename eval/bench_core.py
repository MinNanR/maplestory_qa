"""离线检索基准的"零件层"：数据形状、片段台账、回放抽取、检索器、判定、聚合。

为什么要拆成两个文件
--------------------
    eval/retrieval_bench.py   ← 流程与输出（你每天敲的命令：CLI / 8 阶段编排 / 报告）
    eval/bench_core.py        ← 零件与判定（本文件）

这样"改流程"和"改口径"不会互相踩，而且判定只有一个入口（judge_turn），
它跑在哪里、被谁调用，一眼能看见。

分层（与 eval/runner.py → eval/metrics.py 同构）
------------------------------------------------
    采集侧   load_replay_calls / build_probe_items / make_retrievers   慢、有状态、依赖知识库
    判定侧   judge_turn                                                纯函数 ★你写这里
    聚合侧   aggregate                                                 纯函数

★ 唯一需要你亲手实现的是 judge_turn（文件靠后，有完整口径清单）。
"""

from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Sequence

from backend.config import settings
from backend.knowledge.chunker import split_document
from backend.knowledge.knowledge import KNOWLEDGE_CATALOG, get_knowledge
from backend.knowledge.retrieval import (
    Bm25Index,
    doc_chars,
    retrieve_chunks,
    retrieve_documents,
    search_chunks,
    tokenize,
)
from backend.tool.dispatcher import ToolCallRequest, ToolCallResult, dispatcher
from backend.tool.tools_impl.knowledge import RETRIEVAL_TOOL_NAMES
from backend.tool.tools_impl.boss import BOSS_TOOL_NAMES
from eval.case import Case, norm
from eval.record import RunRecord, load_run

# 要报的 k 切点。
# 6  ≈ 一次工具调用的典型片段数（chunk_top_k）
# 24 ≈ 一轮里多次工具调用的注入总量（002 里 multi_hop 平均 6 次调用 × ≤6 片段）
KS: tuple[int, ...] = (1, 3, 5, 10, 20, 24)

BM25_K1, BM25_B = 1.5, 0.75


# ---------------------------------------------------------------------------
# 数据形状
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Hit:
    """一次检索返回的一个结果（按名次排列）。

    doc 级检索器（跑在目录条目上）没有片段，chunk_id 为空串 ——
    判定时必须据此把 anchor_hit 全部填 None，而不是 0。
    """

    doc_id: str
    chunk_id: str = ""
    score: float = 0.0


@dataclass(frozen=True)
class ChunkInfo:
    chunk_id: str  # "skill_adele#12"
    doc_id: str  # "skill_adele"
    seq: int  # 12
    title: str
    heading_path: str
    text: str  # 原文
    text_norm: str  # norm(原文)，建台账时算一次，判定时零开销


@dataclass(frozen=True)
class AnchorInfo:
    anchor: str  # 锚点原串（台账的键）
    anchor_norm: str  # 规范化后的锚点
    chunk_ids: frozenset[str]  # 包含该锚点的片段
    doc_ids: frozenset[str]  # 由 chunk_ids 派生
    concat_docs: frozenset[str]  # 只在"文档全部片段拼接"里可达的文档（STRADDLE 判据）
    tier: str  # "OK" | "STRADDLE" | "UNREACHABLE"


@dataclass(frozen=True)
class LedgerStats:
    docs: int
    chunks: int
    no_text: tuple[str, ...]  # 有目录条目但读不到正文的文档
    anchors_ok: int
    anchors_straddle: int
    anchors_unreachable: int
    build_s: float


@dataclass(frozen=True)
class ChunkLedger:
    """知识库的离线只读快照（三张索引 + 自校验统计）。

    刻意**不复用** retrieval.py 的模块级 _CHUNKS：那份是生产代码的缓存，
    拿它当台账会让"回放校验"变成同义反复（两边永远相等，抓不到任何漂移）。
    这里独立重新分块一次，参数取 settings —— 两边一旦不一致，doc_chars
    交叉校验会立刻报出来。
    """

    chunks: dict[str, ChunkInfo]  # chunk_id -> ChunkInfo
    docs: dict[str, tuple[str, ...]]  # doc_id -> chunk_id 元组（按 seq 升序）
    anchors: dict[str, AnchorInfo]  # 锚点原串 -> AnchorInfo
    doc_titles: dict[str, str]  # doc_id -> 文档 title
    domain_norm: dict[str, str]  # doc_id -> norm(该文档全部片段拼接)
    stats: LedgerStats

    # —— 三个访问器：判定只准用这三个，别让判定逻辑长进台账 ——
    def doc_of(self, chunk_id: str) -> str:
        return self.chunks[chunk_id].doc_id

    def text_norm_of(self, chunk_id: str) -> str:
        return self.chunks[chunk_id].text_norm

    def anchor_hit(self, chunk_ids: Iterable[str], anchor: str) -> bool:
        """该锚点是否出现在这堆片段里的任意一个之中。

        与 eval/metrics.judge 的 `any(norm(a) in norm(t) for t in texts)`
        **逐位等价**（前提是台账与线上分块同源，由 doc_chars 交叉校验保证）。
        """
        info = self.anchors.get(anchor)
        if info is None:
            return False
        return bool(info.chunk_ids & set(chunk_ids))


@dataclass(frozen=True)
class TurnTarget:
    """一轮用例里"可测的部分"。

    注意：只装期望，不装答案。答案质量（must_contain）不归检索基准管。
    """

    case_id: str
    category: str
    turn_idx: int
    query: str
    expect_docs: tuple[str, ...]
    expect_docs_any: tuple[str, ...]
    anchors: tuple[str, ...]
    expect_no_retrieval: bool

    @property
    def scored(self) -> bool:
        """该轮有没有"检索侧"的断言可判。

        负样本轮（expect_no_retrieval）断言的是"模型不该调工具"，
        那是编排决策，不是检索质量 —— 基准里显式跳过并计数，不能静默丢。
        """
        return bool(self.expect_docs or self.expect_docs_any or self.anchors)

    @property
    def skip_reason(self) -> str:
        if self.scored:
            return ""
        return "no_retrieval" if self.expect_no_retrieval else "no_expect"


@dataclass
class TurnScore:
    """一轮 × 一个检索器的判定结果。

    字段由 judge_turn 填充；报告与聚合只消费这里，不再回头碰检索或台账。
    """

    case_id: str
    category: str
    turn_idx: int
    retriever: str
    granularity: str = "chunk"
    doc_recall: dict[int, float | None] = field(default_factory=dict)
    perfect: dict[int, bool | None] = field(default_factory=dict)
    anchor_hit: dict[int, float | None] = field(default_factory=dict)
    any_hit: dict[int, bool | None] = field(default_factory=dict)
    mrr: float | None = None
    first_rank: dict[str, int | None] = field(default_factory=dict)
    n_expected_docs: int = 0
    n_anchors: int = 0
    skipped: str = ""  # "" = 参与统计；否则是跳过原因

    @property
    def scored(self) -> bool:
        return not self.skipped


@dataclass(frozen=True)
class ProbeItem:
    """一次"拿去检索"的输入。

    queries 是**查询词**，不是用户原句的重复：P1 是原句，P3 是二跳关键词。
    多个查询词由检索器自行合并打分（线上工具也是这么做的）。

    source_docs 只在 P3 用：原始那一轮的 expect_docs。用来校验
    "你写的二跳词是不是真的能从第一跳文档里学到"。
    """

    target: TurnTarget
    queries: tuple[str, ...]
    source: str  # "p1" | "p2" | "p3"
    source_docs: tuple[str, ...] = ()


Retriever = Callable[[Sequence[str], int], list[Hit]]

# 分词器标识由 `_tok_label()` 按**语义探测**后写入产物，不再写死常量：
# backend 的分词实现会演进（W3-a 就把它从单字改成了单字+双字），
# 写死的标签会在改动后继续撒谎，而产物恰恰是用来解释"两次 run 为什么不一样"的。
TOK_UNKNOWN = "unknown"  # 尚未探测；RetrieverSpec 的默认值


@dataclass(frozen=True)
class RetrieverSpec:
    name: str
    granularity: str  # "doc" | "chunk"
    fn: Retriever
    # 该检索器**实际使用**的分词器。必须逐检索器记录：
    # 只写一个全局值会在"基线用单字、变体用双字"时撒谎。
    tokenizer: str = TOK_UNKNOWN


# ---------------------------------------------------------------------------
# 阶段 2：片段台账
# ---------------------------------------------------------------------------


def build_ledger(anchors: Iterable[str]) -> ChunkLedger:
    """把知识库切成片段并建三张索引（chunk→正文 / doc→片段 / 锚点→片段）。

    anchors 作为入参传进来（来自用例），台账自己不读用例 ——
    这样它只依赖"知识库 + 锚点串"，将来加探针也不会碰它。
    """
    t0 = time.perf_counter()
    chunks: dict[str, ChunkInfo] = {}
    docs: dict[str, tuple[str, ...]] = {}
    domain_norm: dict[str, str] = {}
    doc_titles: dict[str, str] = {}
    no_text: list[str] = []

    for doc_id, info in sorted(KNOWLEDGE_CATALOG.items()):
        title = str(info.get("title") or doc_id)
        text = get_knowledge(doc_id)
        if not text:
            # 对齐 retrieval._ensure_indexes 里那句 `if not text: continue`
            no_text.append(doc_id)
            continue

        pieces = split_document(
            text,
            doc_id,
            title,
            # ★ 必须与 retrieval._ensure_indexes 同源，否则 chunk_id 会指向别的片段
            min_chars=settings.chunk_min_chars,
            max_chars=settings.chunk_max_chars,
        )
        docs[doc_id] = tuple(c.chunk_id for c in pieces)
        doc_titles[doc_id] = title
        # 与 eval.case.build_chunk_domain 的定义逐字相同：norm("".join(片段文本))
        domain_norm[doc_id] = norm("".join(c.text for c in pieces))
        for c in pieces:
            chunks[c.chunk_id] = ChunkInfo(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                seq=c.seq,
                title=c.title,
                heading_path=c.heading_path,
                text=c.text,
                text_norm=norm(c.text),
            )

    anchor_info: dict[str, AnchorInfo] = {}
    for anchor in dict.fromkeys(anchors):  # 保序去重
        an = norm(anchor)
        hit = frozenset(
            cid for cid, ci in chunks.items() if an and an in ci.text_norm
        )
        concat = frozenset(
            d for d, t in domain_norm.items() if an and an in t
        )
        if hit:
            tier = "OK"
        elif concat:
            tier = "STRADDLE"  # 只在拼接文本里可达 → 线上永不可能命中
        else:
            tier = "UNREACHABLE"
        anchor_info[anchor] = AnchorInfo(
            anchor=anchor,
            anchor_norm=an,
            chunk_ids=hit,
            doc_ids=frozenset(chunks[cid].doc_id for cid in hit),
            concat_docs=concat,
            tier=tier,
        )

    tiers = [a.tier for a in anchor_info.values()]
    stats = LedgerStats(
        docs=len(docs),
        chunks=len(chunks),
        no_text=tuple(no_text),
        anchors_ok=tiers.count("OK"),
        anchors_straddle=tiers.count("STRADDLE"),
        anchors_unreachable=tiers.count("UNREACHABLE"),
        build_s=time.perf_counter() - t0,
    )
    return ChunkLedger(
        chunks=chunks,
        docs=docs,
        anchors=anchor_info,
        doc_titles=doc_titles,
        domain_norm=domain_norm,
        stats=stats,
    )


def validate_ledger(
    ledger: ChunkLedger, targets: Sequence[TurnTarget] | None = None
) -> tuple[list[str], list[str]]:
    """台账闸门。返回 (fatal, warnings)：fatal 由调用方 sys.exit，warnings 只打印。

    检查顺序刻意是"便宜的在前、会连累后面的 fail-fast"：
      1) chunk_id 构造不变式（错了两张索引全废）
      2) seq 连续（漏片段）
      3) 锚点可达（入参对不对）
      4) doc_chars 交叉校验（最贵，但价值最高）
    """
    fatal: list[str] = []
    warnings: list[str] = []

    # 1) chunk_id 不变式：分隔符 # 被 runner / metrics / 回放三处依赖
    for ci in ledger.chunks.values():
        if "#" in ci.doc_id:
            fatal.append(f"文档 id 含分隔符 '#'：{ci.doc_id!r}（会让 split('#')[0] 截断）")
        if ci.chunk_id != f"{ci.doc_id}#{ci.seq}":
            fatal.append(f"片段 id 与 doc_id+seq 不符：{ci.chunk_id!r}")
        if ledger.chunks.get(ci.chunk_id) is not ci:
            fatal.append(f"片段 id 在 chunks 中不是同一个对象：{ci.chunk_id!r}")
    if len(ledger.chunks) != sum(len(v) for v in ledger.docs.values()):
        fatal.append("chunks 与 docs 的片段数不一致（有键碰撞被静默覆盖）")
    if fatal:
        return fatal, warnings

    # 2) seq 从 0 连续：出现空洞说明有片段被过滤掉了
    for doc_id, ids in ledger.docs.items():
        seqs = [ledger.chunks[cid].seq for cid in ids]
        if seqs != list(range(len(seqs))):
            fatal.append(f"文档 {doc_id} 的 seq 不连续：{seqs}")
    if fatal:
        return fatal, warnings

    # 3) 锚点必须可达（UNREACHABLE = 该断言永红）
    for anchor, ai in sorted(ledger.anchors.items()):
        if ai.tier == "UNREACHABLE":
            fatal.append(f"锚点在任何片段里都不存在（断言永红）：{anchor!r}")

    # 4) 交叉校验：分块结果与线上索引逐文档字符数一致
    #    这一条能提前抓住"分块参数漂移"，比阶段 3-A 的回放校验更早。
    for doc_id in sorted(ledger.docs):
        expected = doc_chars(doc_id)
        actual = sum(len(ledger.chunks[cid].text) for cid in ledger.docs[doc_id])
        if actual != expected:
            fatal.append(
                f"文档 {doc_id}：字符数 ledger={actual} 线上索引={expected}"
                "（分块参数不一致 / 知识库在两次分块之间被改过）"
            )

    # —— 以下只是告警，不阻断 ——
    for anchor, ai in sorted(ledger.anchors.items()):
        if ai.tier == "STRADDLE":
            where = _anchor_where(anchor, targets)
            warnings.append(
                f"STRADDLE 锚点 {anchor!r}（{where}）：只在文档拼接文本里可达，"
                "单个片段里不存在 → 线上判定永远命中不了"
            )
    if ledger.stats.no_text:
        warnings.append(
            "有目录条目但读不到正文（模型在目录里看得见、检索永远取不到）："
            + ", ".join(ledger.stats.no_text)
        )
    return fatal, warnings


def _anchor_where(anchor: str, targets: Sequence[TurnTarget] | None) -> str:
    if not targets:
        return "未在本次用例中出现"
    spots = [
        f"{t.case_id}:t{t.turn_idx}"
        for t in targets
        if anchor in t.anchors
    ]
    return ", ".join(spots) if spots else "未在本次用例中出现"


# ---------------------------------------------------------------------------
# 阶段 3-B：探针输入（P1 原句 / P2 手写探针 / P3 二跳词）
# ---------------------------------------------------------------------------


def target_from_case(case: Case, turn_idx: int) -> TurnTarget:
    t = case.turns[turn_idx]
    return TurnTarget(
        case_id=case.id,
        category=case.category,
        turn_idx=turn_idx,
        query=t.query,
        expect_docs=tuple(t.expect_doc_ids),
        expect_docs_any=tuple(t.expect_doc_ids_any),
        anchors=tuple(t.expect_context_contains),
        expect_no_retrieval=bool(t.expect_no_retrieval),
    )


def load_targets(cases: Sequence[Case]) -> list[TurnTarget]:
    return [
        target_from_case(c, i)
        for c in cases
        for i in range(len(c.turns))
    ]


def target_from_snapshot(snapshot: dict, turn_idx: int) -> TurnTarget:
    """从**录制里的用例快照**建 target（不是从当前 eval/case 重新加载）。

    round-trip 必须走这一条：metrics.judge 读的就是这份快照，
    两边只有对着同一份期望，比较才有意义。
    """
    turns = snapshot.get("turns") or []
    t: dict = turns[turn_idx]
    return TurnTarget(
        case_id=str(snapshot.get("id") or ""),
        category=str(snapshot.get("category") or ""),
        turn_idx=turn_idx,
        query=str(t.get("query") or ""),
        expect_docs=tuple(t.get("expect_doc_ids") or []),
        expect_docs_any=tuple(t.get("expect_doc_ids_any") or []),
        anchors=tuple(t.get("expect_context_contains") or []),
        expect_no_retrieval=bool(t.get("expect_no_retrieval")),
    )


def load_probe_file(path: str) -> list[dict]:
    """读探针文件（JSONL）。写错一个字母就静默少测一轮，所以这里逐条校验。

    用 utf-8-sig 打开：记事本 / Excel 另存的 UTF-8 会带 BOM，
    `json.loads` 会因为 "Unexpected UTF-8 BOM" 直接失败 —— 这个报错
    看着像 JSON 写坏了，实际只是保存方式，没必要让人踩一次。
    """
    entries: list[dict] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            where = f"{path}:{line_no}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where} JSON 解析失败：{e}") from e
            if not isinstance(raw, dict):
                raise ValueError(f"{where} 必须是对象")
            if not raw.get("case_id"):
                raise ValueError(f"{where} 缺少 case_id")
            if not isinstance(raw.get("turn"), int):
                raise ValueError(f"{where} 缺少整数 turn")
            entries.append(raw)
    return entries


def build_probe_items(
    kind: str,
    targets: Sequence[TurnTarget],
    probe_path: str | None = None,
) -> list[ProbeItem]:
    """按输入路径构造检索请求。

    p1 = 用户原句（下界：自然语言直查）
    p2 = 手写探针词（上界：检索器能力；必须写"不知道答案的人会写的词"）
    p3 = 二跳检索词（专门回答 002 的两个失败：第二跳的词对了，检索器能不能找到那篇）
    """
    if kind == "p1":
        return [ProbeItem(t, (t.query,), "p1") for t in targets]
    if kind not in ("p2", "p3"):
        raise ValueError(f"未知的 --input：{kind!r}（可用：p1 / p2 / p3）")
    if not probe_path:
        raise ValueError(f"--input {kind} 需要 --probe 指向探针文件（如 eval/bench/probe.jsonl）")

    by_key = {(t.case_id, t.turn_idx): t for t in targets}
    entries = load_probe_file(probe_path)
    items: list[ProbeItem] = []
    problems: list[str] = []

    for e in entries:
        key = (str(e["case_id"]), int(e["turn"]))
        target = by_key.get(key)
        if target is None:
            problems.append(f"{key[0]}:t{key[1]} 不在本次选中/加载的用例里")
            continue
        if kind == "p2":
            queries = [str(q) for q in (e.get("queries") or []) if str(q).strip()]
            if not queries:
                problems.append(f"{key[0]}:t{key[1]} 的 queries 为空")
                continue
            items.append(ProbeItem(target, tuple(queries), "p2"))
        else:
            hop = e.get("hop2") or {}
            queries = [str(q) for q in (hop.get("queries") or []) if str(q).strip()]
            docs = [str(d) for d in (hop.get("expect_doc_ids") or []) if str(d).strip()]
            if not queries or not docs:
                problems.append(f"{key[0]}:t{key[1]} 的 hop2 缺少 queries 或 expect_doc_ids")
                continue
            # 第二跳的文档必须是该轮 expect_docs 的子集：P3 是在同一轮里
            # 单独考"第二跳能不能找到"，不是给这一轮换一套期望。
            extra = set(docs) - set(target.expect_docs)
            if extra:
                problems.append(
                    f"{key[0]}:t{key[1]} 的 hop2.expect_doc_ids 不在该轮 "
                    f"expect_doc_ids 里：{sorted(extra)}"
                )
                continue
            hop_target = TurnTarget(
                case_id=target.case_id,
                category=target.category,
                turn_idx=target.turn_idx,
                query=" ".join(queries),
                expect_docs=tuple(docs),
                expect_docs_any=(),
                anchors=(),
                expect_no_retrieval=False,
            )
            items.append(
                ProbeItem(
                    hop_target,
                    tuple(queries),
                    "p3",
                    source_docs=target.expect_docs,
                )
            )

    if problems:
        raise ValueError("探针文件有问题：\n  - " + "\n  - ".join(problems))
    return items


def probe_coverage(
    targets: Sequence[TurnTarget], items: Sequence[ProbeItem], kind: str = "p2"
) -> tuple[list[str], int]:
    """探针文件没覆盖到的轮，以及本模式要求覆盖的总轮数。

    静默少测是这个基准里最难发现的错：分母变小、分数变好看，而报告一字不差。
    所以调用方必须把"缺几条 / 该有几条"一起打出来。

    两种模式的覆盖要求不同：
      p2（上界探针）要求覆盖**全部可判轮** —— 报告按 category 分组，
         每格 n 太小就没法横向比。
      p3（二跳探针）只要求覆盖 multi_hop —— "第二跳"只存在于依赖型多跳。
         multi_turn 里那些一轮要两篇文档的题是**并列要求**，不是依赖链，
         没有"第二跳"可言，不该被要求写。
    """
    if kind == "p3":
        required = [t for t in targets if t.scored and t.category == "multi_hop"]
    else:
        required = [t for t in targets if t.scored]
    covered = {(i.target.case_id, i.target.turn_idx) for i in items}
    missing = [
        f"{t.case_id}:t{t.turn_idx}"
        for t in required
        if (t.case_id, t.turn_idx) not in covered
    ]
    return missing, len(required)


def probe_hop_reachability(
    ledger: ChunkLedger, items: Sequence[ProbeItem]
) -> list[str]:
    """P3 的公平性检查：探针词必须能从**第一跳文档**里学到。

    如果写的词只出现在第二跳那篇文档里，模型就不可能知道它 ——
    这样的探针会给出一个漂亮的 1.00，然后骗你去做一个其实没用的工具。
    这是 P3 最容易犯、也最贵的错，所以单独查。

    用 WARN 而不是 FAIL：允许"第一跳里换个说法"这类合理改写
    （比如第一跳写 `Zero Shadow Rain`，你探针写 `Shadow Rain`）。
    """
    notes: list[str] = []
    for item in items:
        if item.source != "p3" or not item.source_docs:
            continue
        second = set(item.target.expect_docs)
        first = [d for d in item.source_docs if d not in second]
        if not first:
            continue  # 三篇的那两条可能全算第二跳，没有第一跳可比
        haystack = "".join(ledger.domain_norm.get(d, "") for d in first)
        if not any(norm(q) in haystack for q in item.queries):
            notes.append(
                f"{item.target.case_id}:t{item.target.turn_idx} 探针词 "
                f"{list(item.queries)} 在第一跳文档 {first} 里找不到 —— "
                f"模型不可能知道它，这条探针不公平"
            )
    return notes


# ---------------------------------------------------------------------------
# 阶段 4：检索器
# ---------------------------------------------------------------------------


def _merge_queries(queries: Sequence[str]) -> str:
    return " ".join(q for q in queries if q and q.strip())


_WORD_RE = re.compile(r"[a-zA-Z0-9]+")

def _tokenize_uni_bi(text: str) -> list[str]:
    """单字 + 相邻双字（bigram）混合分词 —— W3-a 的候选方案。

    CJK 连续片段内同时产出 unigram 与 bigram，ASCII 仍按整词：
        "强化核心" → 强 化 核 心 强化 化核 核心
    保留 unigram 是兜底：bigram 要求两字连续，单字至少还能召回；
    纯 bigram 会让"只命中一个字"的查询彻底落空。
    """
    text = (text or "").lower()
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if "\u4e00" <= ch <= "\u9fff":
            # 收集连续 CJK 片段：bigram 只在片段内生成，不跨标点/空格
            j = i
            while j < n and "\u4e00" <= text[j] <= "\u9fff":
                j += 1
            seg = text[i:j]
            out.extend(seg)                                      # unigram
            out.extend(seg[k : k + 2] for k in range(len(seg) - 1))  # bigram
            i = j
        else:
            m = _WORD_RE.match(text, i)
            if m:
                out.append(m.group())
                i = m.end()
            else:
                i += 1
    return out

def _tokenizer_kind(fn: Callable[[str], list[str]]) -> str:
    """用一段探针文本判断分词器**当前**的语义，而不是按函数名猜。"""
    try:
        toks = set(fn("强化核心 HEXA"))
    except Exception:  # noqa: BLE001 - 探测失败不该让整轮跑不起来
        return TOK_UNKNOWN
    uni, bi = "强" in toks, "强化" in toks
    if uni and bi:
        return "cjk_char+bigram"
    if uni:
        return "cjk_char"
    if bi:
        return "cjk_bigram"
    return TOK_UNKNOWN


def _tok_label(fn: Callable[[str], list[str]]) -> str:
    """分词器的可读标识（写进产物，否则"两次 run 为什么不一样"无从解释）。"""
    if fn is tokenize:
        source = "backend"
    elif fn is _tokenize_uni_bi:
        source = "bench"
    else:
        source = f"custom({getattr(fn, '__name__', 'anonymous')})"
    return f"{source}:{_tokenizer_kind(fn)}"


def make_retrievers(
    ledger: ChunkLedger,
    *,
    tokenize_fn: Callable[[str], list[str]] = tokenize,
    tokenize_fn_bi: Callable[[str], list[str]] | None = _tokenize_uni_bi,
    heading_alphas: Sequence[float] = (),
    chunk_min_score: float = 0.0,
    nav_docs: int = 3,
) -> dict[str, RetrieverSpec]:
    """构造检索器。全部在 bench 内实现，不改 backend。

    doc_level        目录条目 BM25（候选方案，**不是现状**：线上是模型读 sub_catalog）
    chunk_global     全库片段 BM25（上限 / oracle，同时是 W2 那个工具的原型）
    chunk_global_bi  同上的 bigram 变体（W3-a 候选）；`tokenize_fn_bi=None` 时不注册
    backend_search   `search_chunks` 的离线替身（搬运校验用）
    two_stage_nav    目录前 N 篇 → 篇内取片段（现状路径的近似，见下面的告警）
    rrf              空壳，W3-c 再实现

    `heading_alphas` 非空时（W3-b），额外注册：

    in_doc                   固定 top-1 文档后的篇内排序（生产 `retrieval_in_document` 的形态）
    in_doc_heading_a{α}      同上 + 标题命中加成
    chunk_global_heading_a{α} 全局检索 + 标题命中加成

    `in_doc` 是这组的**对照**：同一篇文档、同一份预算，只差排序公式。
    没有它，就分不清"标题加权有用"和"文档选对了"。
    """

    def _build_index(fn: Callable[[str], list[str]]) -> Bm25Index:
        idx = Bm25Index(k1=BM25_K1, b=BM25_B)
        for cid, ci in ledger.chunks.items():
            idx.add_doc(cid, fn(ci.text))
        idx.build()
        return idx

    def _global(index: Bm25Index, fn: Callable[[str], list[str]]) -> Retriever:
        """全库片段检索的共用实现：分词器与索引由外部注入。"""

        def run(queries: Sequence[str], k: int) -> list[Hit]:
            q_tokens: list[str] = []
            for q in queries:
                q_tokens.extend(fn(q))
            hits: list[Hit] = []
            for cid, score in index.score(q_tokens):
                if score < chunk_min_score:
                    break  # 已按分数降序
                ci = ledger.chunks[cid]
                hits.append(Hit(doc_id=ci.doc_id, chunk_id=cid, score=score))
                if len(hits) >= k:
                    break
            return hits

        return run

    chunk_index = _build_index(tokenize_fn)
    chunk_global = _global(chunk_index, tokenize_fn)

    bi_index = _build_index(tokenize_fn_bi) if tokenize_fn_bi is not None else None
    chunk_global_bi = (
        _global(bi_index, tokenize_fn_bi)
        if bi_index is not None and tokenize_fn_bi is not None
        else None
    )

    def _heading_sets(tokenize_fn: Callable[[str], list[str]]) -> dict[str, set[str]]:
        """每个片段的标题词元集合（heading_path 为空 → 空集）。"""
        return {
            cid: set(tokenize_fn(ci.heading_path or ""))
            for cid, ci in ledger.chunks.items()
        }

    def _boost(score: float, q_set: set[str], heading: set[str], alpha: float) -> float:
        """标题命中率加成。

        用**乘性**而不是加性：BM25 分数跨查询差一个量级（5~150），
        加一个 0~1 的常数等于没加。`alpha=1` 表示标题全中最多翻倍。
        """
        if not alpha or not q_set or not heading:
            return score
        return score * (1.0 + alpha * (len(q_set & heading) / len(q_set)))

    def _global_heading(
        index: Bm25Index, tokenize_fn: Callable[[str], list[str]], alpha: float
    ) -> Retriever:
        """全库片段检索 + 标题命中加成（W3-b 的全局形态）。"""
        hs = _heading_sets(tokenize_fn)

        def run(queries: Sequence[str], k: int) -> list[Hit]:
            q_tokens: list[str] = []
            for q in queries:
                q_tokens.extend(tokenize_fn(q))
            q_set = set(q_tokens)
            scored = [
                (cid, _boost(s, q_set, hs.get(cid, set()), alpha))
                for cid, s in index.score(q_tokens)
            ]
            scored.sort(key=lambda kv: (-kv[1], kv[0]))
            hits: list[Hit] = []
            for cid, score in scored:
                if score < chunk_min_score:
                    break
                hits.append(
                    Hit(doc_id=ledger.chunks[cid].doc_id, chunk_id=cid, score=score)
                )
                if len(hits) >= k:
                    break
            return hits

        return run

    def _in_doc(
        index: Bm25Index, tokenize_fn: Callable[[str], list[str]], alpha: float
    ) -> Retriever:
        """固定 top-1 文档后的**篇内**排序 —— 生产 `retrieval_in_document` 的形态。

        与 two_stage_nav 的区别：一次只覆盖一篇，且没有"每篇至少一段"的兜底。
        所以它量的是"篇内排序好不好"，而不是"多篇之间怎么分配预算"。
        这正是 004 §7 A 组（doc=1.0 但 ctx=0.0）所处的层次。
        """
        hs = _heading_sets(tokenize_fn) if alpha else {}

        def run(queries: Sequence[str], k: int) -> list[Hit]:
            q = _merge_queries(queries)
            docs = [d for d, _ in retrieve_documents(q, top_n=1)]
            if not docs:
                return []
            doc_id = docs[0]

            q_tokens: list[str] = []
            for x in queries:
                q_tokens.extend(tokenize_fn(x))
            q_set = set(q_tokens)
            raw = dict(index.score(q_tokens))
            memo: dict[str, float] = {}

            def sc(cid: str) -> float:
                if cid not in memo:
                    memo[cid] = _boost(
                        raw.get(cid, 0.0), q_set, hs.get(cid, set()), alpha
                    )
                return memo[cid]

            ids = sorted(
                ledger.docs[doc_id], key=lambda c: (-sc(c), ledger.chunks[c].seq)
            )
            out: list[Hit] = []
            used = 0
            budget = settings.max_chars_per_tool_call
            limit = min(k, settings.chunk_top_k)
            for cid in ids:
                if len(out) >= limit:
                    break
                text_len = len(ledger.chunks[cid].text)
                if used + text_len > budget:
                    continue  # 与生产一致：装不下就跳过，不终止
                out.append(Hit(doc_id=doc_id, chunk_id=cid, score=sc(cid)))
                used += text_len
            return out

        return run

    def doc_level(queries: Sequence[str], k: int) -> list[Hit]:
        docs = retrieve_documents(_merge_queries(queries), top_n=k)
        return [Hit(doc_id=d, score=s) for d, s in docs]

    def backend_search(queries: Sequence[str], k: int) -> list[Hit]:
        """backend 的 `search_chunks` 在 bench 里的替身（搬运校验用）。

        对照对象**随 backend 的配置变**：W3-b 之后 backend 加了标题加权与 bigram，
        所以它不再与 `chunk_global` 对齐，而是与 `chunk_global_heading_a<α>` 对齐。
        用 `--mode parity` 比较两者（默认会自动选对参考对象）。

        参数取"全部文档、每篇 1 段、预算不限"，把归并和预算都放到最松，
        这样剩下的差异只可能来自排序本身。
        """
        chunks = search_chunks(
            list(queries),
            top_n_docs=None,
            top_k_chunks=1,
            max_chars=10**9,
            min_score=0.0,
        )
        return [
            Hit(doc_id=c.doc_id, chunk_id=c.chunk_id, score=0.0) for c in chunks
        ]

    def two_stage_nav(queries: Sequence[str], k: int) -> list[Hit]:
        """近似现状的"先选文档、再取片段"。

        ⚠️ 两个已知偏差，报告里必须注明，否则会高估现状：
        1. retrieve_chunks 的第一遍是"**每个文档至少返回一段**"，fits() 只看字符
           预算、不看分数 —— 候选文档一多，就会塞进一堆零命中的兜底片段，
           anchor_hit 因此虚高。所以这里把候选压到 nav_docs 篇（默认 3）。
        2. 这个函数不返回分数（生产接口刻意不带分数），score 一律填 0.0。
        """
        q = _merge_queries(queries)
        docs = [d for d, _ in retrieve_documents(q, top_n=nav_docs)]
        if not docs:
            return []
        chunks = retrieve_chunks(
            q,
            docs,
            top_k=settings.chunk_top_k,
            max_chars=settings.knowledge_max_chars,
        )
        return [
            Hit(doc_id=c.doc_id, chunk_id=c.chunk_id, score=0.0)
            for c in chunks[:k]
        ]

    def rrf(queries: Sequence[str], k: int) -> list[Hit]:
        raise NotImplementedError(
            "rrf 融合属于 W3-c：先拿 doc_level 与 chunk_global 两路有序结果，"
            "再按 1/(60+rank) 累加合并。现在它是插槽，不是待办。"
        )

    specs: dict[str, RetrieverSpec] = {
        "doc_level": RetrieverSpec(
            "doc_level", "doc", doc_level, _tok_label(tokenize)
        ),
        "chunk_global": RetrieverSpec(
            "chunk_global", "chunk", chunk_global, _tok_label(tokenize_fn)
        ),
    }
    if chunk_global_bi is not None and tokenize_fn_bi is not None:
        specs["chunk_global_bi"] = RetrieverSpec(
            "chunk_global_bi", "chunk", chunk_global_bi, _tok_label(tokenize_fn_bi)
        )
    specs["backend_search"] = RetrieverSpec(
        "backend_search", "chunk", backend_search, _tok_label(tokenize)
    )
    specs["two_stage_nav"] = RetrieverSpec(
        "two_stage_nav", "chunk", two_stage_nav, _tok_label(tokenize)
    )

    if heading_alphas:
        label = _tok_label(tokenize_fn)
        specs["in_doc"] = RetrieverSpec(
            "in_doc", "chunk", _in_doc(chunk_index, tokenize_fn, 0.0), label
        )
        for alpha in heading_alphas:
            tag = f"a{alpha:g}"
            specs[f"in_doc_heading_{tag}"] = RetrieverSpec(
                f"in_doc_heading_{tag}",
                "chunk",
                _in_doc(chunk_index, tokenize_fn, float(alpha)),
                label,
            )
            specs[f"chunk_global_heading_{tag}"] = RetrieverSpec(
                f"chunk_global_heading_{tag}",
                "chunk",
                _global_heading(chunk_index, tokenize_fn, float(alpha)),
                label,
            )
            # 组合变体：bigram + 标题加权。两刀若可叠加，最终进 backend 的就是它。
            if bi_index is not None and tokenize_fn_bi is not None:
                specs[f"chunk_global_bi_heading_{tag}"] = RetrieverSpec(
                    f"chunk_global_bi_heading_{tag}",
                    "chunk",
                    _global_heading(bi_index, tokenize_fn_bi, float(alpha)),
                    _tok_label(tokenize_fn_bi),
                )

    specs["rrf"] = RetrieverSpec("rrf", "chunk", rrf, "n/a")
    return specs


# ---------------------------------------------------------------------------
# 阶段 3-A：回放（P0）—— 用录制里的参数原样重跑，逐位比对
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayCall:
    case_id: str
    turn_idx: int
    span_idx: int
    tool: str
    params: str  # 录制里的原始 JSON 串，原样喂 dispatcher
    kind: str  # "retrieval" | "catalog" | "boss"
    expect_chunk_ids: tuple[str, ...]
    expect_boss_ids: tuple[int, ...]
    expect_chars: int


@dataclass
class ReplayBundle:
    calls: list[ReplayCall] = field(default_factory=list)
    skipped_deduped: int = 0
    skipped_failed: int = 0
    skipped_other: int = 0
    run_id: str = ""
    started_at: str = ""
    run_cases_hash: str = ""

    @property
    def n_retrieval(self) -> int:
        return sum(1 for c in self.calls if c.kind == "retrieval")

    @property
    def n_catalog(self) -> int:
        return sum(1 for c in self.calls if c.kind == "catalog")

    @property
    def n_boss(self) -> int:
        return sum(1 for c in self.calls if c.kind == "boss")


def load_replay_calls(
    run_path: str, allowed_case_ids: set[str] | None = None
) -> ReplayBundle:
    """从录制里抽出可重放的调用，并显式分出四类。

    四类必须分开计数，否则分母是错的、一致率会虚高：
      retrieval  检索类（有 chunk_ids 也好、返回"未能找到"也好，都要比）
      catalog    目录类（structured 为空，只比 chars_count）
      deduped    被去重拦下的（返回的是提示文本，不是真实输出 → 必须跳过）
      failed     调用失败（没有可比内容）
    """
    run: RunRecord = load_run(run_path)
    bundle = ReplayBundle(
        run_id=run.run_id,
        started_at=run.started_at,
        run_cases_hash=str((run.meta or {}).get("cases_hash") or ""),
    )

    for case_rec in run.cases:
        case_id = str(case_rec.case.get("id") or "")
        if allowed_case_ids is not None and case_id not in allowed_case_ids:
            continue
        for turn in case_rec.turns:
            for span_idx, span in enumerate(turn.spans or []):
                if span.get("kind") != "tool":
                    continue
                detail = span.get("detail") or {}
                req = detail.get("tool_call_request") or {}
                res = detail.get("tool_call_result") or {}
                name = str(req.get("name") or "")

                if res.get("deduped"):
                    # 去重发生在 ToolExecutor（execution.py），不在 dispatcher：
                    # 直接重放会拿到真实输出，而录制里是 109 字的提示串。
                    bundle.skipped_deduped += 1
                    continue
                if res.get("succeeded") is False:
                    bundle.skipped_failed += 1
                    continue
                if (
                    name not in RETRIEVAL_TOOL_NAMES
                    and name not in BOSS_TOOL_NAMES
                    and not name.startswith("read_knowledge_")
                ):
                    bundle.skipped_other += 1
                    continue

                if name in RETRIEVAL_TOOL_NAMES:
                    kind = "retrieval"
                elif name in BOSS_TOOL_NAMES:
                    kind = "boss"
                else:
                    kind = "catalog"
                structured = res.get("structured") or {}
                bundle.calls.append(
                    ReplayCall(
                        case_id=case_id,
                        turn_idx=turn.turn_idx,
                        span_idx=span_idx,
                        tool=name,
                        params=str(req.get("params") or "{}"),
                        kind=kind,
                        expect_chunk_ids=tuple(structured.get("chunk_ids") or ()),
                        expect_boss_ids=tuple(structured.get("boss_ids") or ()),
                        expect_chars=int(res.get("chars_count") or 0),
                    )
                )
    return bundle


def replay_call(call: ReplayCall) -> ToolCallResult:
    """走 dispatcher 重放：它负责 json.loads、必填校验、按 properties 过滤多余键。

    刻意**不**直接调 retrieval.retrieve_chunks_in_doc —— 两个函数的参数顺序相反
    （工具层 doc_id 在前，检索层 queries 在前），绕过 dispatcher 就等于
    回放了一个"你以为的"链路，而不是真实链路。
    """
    return dispatcher.dispatch(
        ToolCallRequest(
            tool_call_id=f"replay:{call.case_id}:{call.turn_idx}:{call.span_idx}",
            name=call.tool,
            params=call.params,
        )
    )


@dataclass
class ReplayMismatch:
    case_id: str
    turn_idx: int
    tool: str
    params: str
    field: str
    expected: object
    actual: object


@dataclass
class ReplayReport:
    checked: int = 0
    matched: int = 0
    checked_retrieval: int = 0
    matched_retrieval: int = 0
    checked_catalog: int = 0
    matched_catalog: int = 0
    checked_boss: int = 0
    matched_boss: int = 0
    mismatches: list[ReplayMismatch] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.mismatches


def check_replay(
    bundle: ReplayBundle, *, ignore_chars: bool = False, allow_more: bool = False
) -> ReplayReport:
    """逐位比对（含顺序）。顺序有意义：build_knowledge_block 按它渲染 【片段 i/n】。

    三类各比各的：
      检索类  比 chunk_ids（有序）+ chars_count
      boss 类 比 structured.boss_ids（有序）+ chars_count
      目录类  没有 id（structured 为空），只比 chars_count

    `ignore_chars=True`：只比 id、不比字符数。用途是**改了输出格式**（例如片段头加
    `#chunk_id`）时，仍然能证明"注入的证据集合一个没变"—— 那才是行为是否变化的判据，
    字符数变化只是格式变化的必然结果。默认 False：常规回放仍然要求逐位一致。

    `allow_more=True`：**超集回放**。判据从"逐位相等"放宽成
    "`expect_chunk_ids` 必须仍是 `got_ids` 的**有序前缀**"：
      - 旧录制里的片段一个都不能丢（丢了就是召回回退）；
      - 顺序不能变（变了说明排序逻辑被动了）；
      - 允许在尾部多出片段 —— C1（片段头缩短）/ C3（尾段索引化）都会让同一预算多装片段，
        这是**预期收益**，不是漂移。此时字符数一定变，所以本模式隐含 `ignore_chars`。
    负向保护：既有的 id 少一个、或顺序变了，仍然报错（见 selfcheck_allow_more）。
    """
    report = ReplayReport()
    for call in bundle.calls:
        kind = call.kind
        report.checked += 1
        if kind == "retrieval":
            report.checked_retrieval += 1
        elif kind == "boss":
            report.checked_boss += 1
        else:
            report.checked_catalog += 1

        result = replay_call(call)
        got_ids = tuple((result.structured or {}).get("chunk_ids") or ())
        got_boss = tuple((result.structured or {}).get("boss_ids") or ())
        actual_chars = len(result.content)

        mismatch: ReplayMismatch | None = None
        if not result.succeeded:
            mismatch = ReplayMismatch(
                call.case_id, call.turn_idx, call.tool, call.params,
                "succeeded", True, result.error_msg,
            )
        elif kind == "retrieval" and allow_more:
            # 只允许"尾部追加"：既有片段必须按原顺序原样保留
            if got_ids[: len(call.expect_chunk_ids)] != call.expect_chunk_ids:
                mismatch = ReplayMismatch(
                    call.case_id, call.turn_idx, call.tool, call.params,
                    "chunk_ids(prefix)", call.expect_chunk_ids, got_ids,
                )
        elif kind == "retrieval" and got_ids != call.expect_chunk_ids:
            mismatch = ReplayMismatch(
                call.case_id, call.turn_idx, call.tool, call.params,
                "chunk_ids", call.expect_chunk_ids, got_ids,
            )
        elif kind == "boss" and got_boss != call.expect_boss_ids:
            mismatch = ReplayMismatch(
                call.case_id, call.turn_idx, call.tool, call.params,
                "boss_ids", call.expect_boss_ids, got_boss,
            )
        elif not ignore_chars and not allow_more and actual_chars != call.expect_chars:
            mismatch = ReplayMismatch(
                call.case_id, call.turn_idx, call.tool, call.params,
                "chars_count", call.expect_chars, actual_chars,
            )

        if mismatch is not None:
            report.mismatches.append(mismatch)
            continue

        report.matched += 1
        if kind == "retrieval":
            report.matched_retrieval += 1
        elif kind == "boss":
            report.matched_boss += 1
        else:
            report.matched_catalog += 1
    return report


def selfcheck_allow_more(bundle: ReplayBundle) -> tuple[bool, str]:
    """超集回放的自证（B3）：证明这个放宽**只放宽了该放宽的**。

    三控：
      基线   整份录制的既有片段必须全保留（前缀成立）；
      正控   把某个调用的预期**少一个 id**（模拟"现在多注入一段"）：
             allow_more 必须通过，而逐位模式必须报错 —— 否则这个开关等于没开；
      负控   把预期**多一个不存在的 id**：allow_more 必须报错 —— 否则丢片段会被静默放过。
    """
    calls = [c for c in bundle.calls if c.kind == "retrieval" and c.expect_chunk_ids]
    if not calls:
        return True, "无检索调用，跳过（不影响结论）"

    base = check_replay(bundle, allow_more=True)
    ok_base = base.ok

    single = calls[0]
    shorter = replace(single, expect_chunk_ids=single.expect_chunk_ids[:-1])
    ok_positive = (
        check_replay(ReplayBundle(calls=[shorter]), allow_more=True).ok
        and not check_replay(ReplayBundle(calls=[shorter])).ok
    )

    longer = replace(
        single, expect_chunk_ids=single.expect_chunk_ids + ("__missing__#0",)
    )
    ok_negative = not check_replay(ReplayBundle(calls=[longer]), allow_more=True).ok

    ok = ok_base and ok_positive and ok_negative
    detail = (
        f"基线 {base.matched}/{base.checked}（超集）；"
        f"正控（少 1 个预期）{'通过' if ok_positive else '失败'}；"
        f"负控（多 1 个不存在）{'报错' if ok_negative else '漏过'}"
    )
    return ok, detail


def suggest_doc_ids(bad_doc_id: str, limit: int = 3) -> list[str]:
    """给幻觉 doc_id 找相近的真实 id（自检报告与 W2 的"错误即观察"共用）。"""
    known = sorted(KNOWLEDGE_CATALOG)
    close = difflib.get_close_matches(bad_doc_id, known, n=limit, cutoff=0.7)
    if close:
        return close
    return [d for d in known if bad_doc_id.split("-")[0] in d][:limit]


# ---------------------------------------------------------------------------
# 阶段 5：判定 ★你写这里★
# ---------------------------------------------------------------------------


def judge_turn(
    ledger: ChunkLedger,
    target: TurnTarget,
    hits: Sequence[Hit],
    ks: Sequence[int] = KS,
    granularity: str = "chunk",
) -> TurnScore:
    """★ 把"检索返回的有序结果"折成指标（口径必须与 eval/metrics.judge 同源）。

    这是整个基准里**唯一需要你亲手实现**的函数。管道的其余部分（台账、回放、
    检索器、聚合、报告、自检）都已就绪，它们只消费你返回的 TurnScore。

    输入
    ----
    ledger : ChunkLedger，只读快照。用 ledger.doc_of(cid) / ledger.text_norm_of(cid)
             / ledger.anchor_hit(ids, anchor)。**不要在这里重新分块。**
    target : TurnTarget。只有 target.scored == True 的轮会进到这里
             （负样本轮在调用方就被跳过并计数了）。
    hits   : 检索器返回的**有序**结果（rank 从 1 开始）。doc 级检索器的
             Hit.chunk_id 是空串 —— 没有片段可言。
    ks     : 要报的 k 切点。**只算一次名次，再切片**，不要对每个 k 重跑检索。
    granularity : "chunk" | "doc"。doc 级检索器（跑在目录条目上）没有片段，
             它的 Hit.chunk_id 一律为空串，因此 anchor_hit 必须全 None。

    
    要填的 6 个字段（口径见 eval/metrics.py:202-244）
    ------------------------------------------------
    1. doc_recall[k] = |expect_docs ∩ docs(hits[:k])| / |expect_docs|
       - 只用 target.expect_docs；target.expect_docs_any **不**进这个分母。
       - expect_docs 为空 → None（不是 0.0）；None 不进均值分母。
    2. perfect[k] = (doc_recall[k] == 1.0)；expect_docs 为空 → None。
       多跳题必须看这一列：002 §2.6 规定多跳轮 doc_recall<1.0 就不算过。
    3. anchor_hit[k] = 命中锚点数 / 锚点数
       - "命中" = 该锚点出现在 hits[:k] 里某个**单个片段**中。
         用 ledger.anchor_hit(...) 做集合求交即可，它与
         `any(norm(a) in norm(t) for t in texts)` 逐位等价。
       - 锚点为空 → None。
       - **doc 级检索器（chunk_id 为空）无法判锚点 → 所有 k 都填 None**，
         不要填 0：那会把"没测"报成"没命中"。
    4. any_hit[k] = bool(expect_docs_any ∩ docs(hits[:k]))；为空 → None。
    5. mrr = 1 / (第一个期望文档的名次)；一个都没命中 → 0.0；expect_docs 为空 → None。
    6. first_rank[doc_id] = 该期望文档在 hits 里的最高名次（1 起）；没出现 → None。
       这一列是"问题在召回还是在排序"的唯一判据，不能省。

    纪律
    ----
    - 不要检索、不要读文件、不要联网：judge 必须是纯函数，
      这样改口径不用重跑检索（聚合与报告可以反复重算）。
    - 不要用 target.query 去"猜"命中 —— 判定只认 hits 和 ledger。
    - 写完先跑：`python -m eval.retrieval_bench --mode selfcheck --run run_dir/c5c44bed`
      其中 roundtrip 一项会把你的判定与 eval.metrics.judge 逐轮对比。

    返回
    ----
    TurnScore。**只需要填指标字段**：case_id / category / turn_idx / retriever /
    granularity 这 5 个身份字段由调用方（evaluate）在返回后覆盖，忘了填不会让报告错位。
    skipped 留空（跳过逻辑在调用方，judge 看不到负样本轮）。
    """
    
    expect_docs = set(target.expect_docs)
    doc_recall = {}
    for k in ks:
        got_doc = set([hit.doc_id for hit in hits[:k] if hit.doc_id])
        recall = len(expect_docs & got_doc) / len(expect_docs) if expect_docs else None
        doc_recall[k] = recall
    
    
    perfect = {k: recall == 1.0 if recall is not None else None for k, recall in doc_recall.items()}
    
    anchor_hit = {k: None for k in ks}
    if granularity !="doc" and target.anchors:
        hit_count = {}
        for anchor in target.anchors:
            for k in ks:
                k_chunk_id = [hit.chunk_id for hit in hits[:k] if hit.chunk_id]
                if ledger.anchor_hit(k_chunk_id, anchor):
                    hit_count[k] = hit_count.get(k, 0) + 1
        anchor_hit = {k: hit_count.get(k, 0) / len(target.anchors) for k in ks}
        
        
    any_hit = {}
    expected_docs_any = set(target.expect_docs_any)
    for k in ks:
        got_doc = set([hit.doc_id for hit in hits[:k] if hit.doc_id])
        any_hit[k] = bool(expected_docs_any & got_doc) if expected_docs_any else None
        
    if not expect_docs:
        mrr = None
    else:
        mrr = 0.0
        for rank, hit in enumerate(hits, start=1):
            if hit.doc_id and hit.doc_id in expect_docs:
                mrr = 1.0 / rank
                break
    
    first_rank = {}
    for doc_id in expect_docs:
        rank = None
        for r, hit in enumerate(hits, start=1):
            if hit.doc_id == doc_id:
                rank = r
                break
        first_rank[doc_id] = rank
            
    return TurnScore(
        case_id=target.case_id,
        category=target.category,   
        turn_idx=target.turn_idx,
        retriever="",  # 调用方会覆盖
        granularity="",  # 调用方会覆盖
        doc_recall=doc_recall,
        perfect=perfect,
        anchor_hit=anchor_hit,
        any_hit=any_hit,
        mrr=mrr,
        first_rank=first_rank
    )
    


# ---------------------------------------------------------------------------
# 阶段 6：聚合
# ---------------------------------------------------------------------------


def _mean(values: Iterable[float | None]) -> tuple[float | None, int]:
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


@dataclass
class Summary:
    """一组 TurnScore 的聚合。None 的项跳过，但分母单独记（n_*）。"""

    n: int = 0  # 参与统计的轮数
    skipped: int = 0  # 被跳过的轮数（负样本等）
    doc_recall: dict[int, float | None] = field(default_factory=dict)
    doc_n: dict[int, int] = field(default_factory=dict)
    perfect: dict[int, float | None] = field(default_factory=dict)
    anchor_hit: dict[int, float | None] = field(default_factory=dict)
    anchor_n: dict[int, int] = field(default_factory=dict)
    any_hit: dict[int, float | None] = field(default_factory=dict)
    mrr: float | None = None
    mrr_n: int = 0
    rank_values: list[int | None] = field(default_factory=list)

    def rank_buckets(self) -> dict[str, int]:
        b = {"rank=1": 0, "2-3": 0, "4-10": 0, ">10": 0, "miss": 0}
        for r in self.rank_values:
            if r is None:
                b["miss"] += 1
            elif r == 1:
                b["rank=1"] += 1
            elif r <= 3:
                b["2-3"] += 1
            elif r <= 10:
                b["4-10"] += 1
            else:
                b[">10"] += 1
        return b


def aggregate(scores: Sequence[TurnScore], ks: Sequence[int] = KS) -> Summary:
    scored = [s for s in scores if s.scored]
    out = Summary(n=len(scored), skipped=len(scores) - len(scored))

    for k in ks:
        out.doc_recall[k], out.doc_n[k] = _mean(
            [s.doc_recall.get(k) for s in scored]
        )
        perfect_vals = [
            1.0 if s.perfect.get(k) else 0.0
            for s in scored
            if s.perfect.get(k) is not None
        ]
        out.perfect[k] = (
            sum(perfect_vals) / len(perfect_vals) if perfect_vals else None
        )
        out.anchor_hit[k], out.anchor_n[k] = _mean(
            [s.anchor_hit.get(k) for s in scored]
        )
        any_vals = [
            1.0 if s.any_hit.get(k) else 0.0
            for s in scored
            if s.any_hit.get(k) is not None
        ]
        out.any_hit[k] = sum(any_vals) / len(any_vals) if any_vals else None

    out.mrr, out.mrr_n = _mean([s.mrr for s in scored])
    for s in scored:
        out.rank_values.extend(s.first_rank.values())
    return out


def group_by_category(
    scores: Sequence[TurnScore], ks: Sequence[int] = KS
) -> dict[str, Summary]:
    cats = sorted({s.category for s in scores})
    return {
        c: aggregate([s for s in scores if s.category == c], ks) for c in cats
    }
