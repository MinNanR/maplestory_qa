"""上下文账本（B1 / B2）：从录制里算"这一轮到底被压掉了什么"。

设计约定
--------
1. **只读**：只读录制、只读本地知识索引，不调 LLM、不写任何行为相关的东西。
2. **口径与 `docs/context-baseline.md` 一致**：A1 冻结的数字就是本文件的验收标准；
   两边对不上时，先怀疑本文件。
3. **缺失字段报「不可得」，不填 0**：旧录制没有 `chars_count` / `input_tokens` 时，
   0 会被读成"没有发生"，而真相是"当时没记" —— 这是本项目最贵的一类假绿。
4. **纯逻辑与 I/O 分开**：`*_stats()` 只接受数据、返回数据，`main()` 才读录制。
   因此 B2 的自证可以用合成数据跑，不需要真录制、不需要知识库。
5. **投影模拟用真实代码**：`--projection` 直接调 `backend.conversation.projection.build_message`，
   不另写一份"我以为的裁剪逻辑"。消息对象按 `id()` 归属到组，所以不靠改内容打标记。

用法
----
    python -m eval.context --budget      bench_out/runs/df627e1f
    python -m eval.context --truncation  bench_out/runs/df627e1f
    python -m eval.context --duplicates  bench_out/runs/df627e1f
    python -m eval.context --projection  bench_out/runs/df627e1f [--groups 8]
    python -m eval.context --selfcheck
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from backend.config import settings
from backend.models import AssistantMessage, ChatMessage, ToolCall, ToolMessage, UserMessage
from eval.case import norm
from eval.record import RunRecord, load_run

# 与运行期同一张表：改名或新增检索工具时只改工具层，这里不复制一份。
from backend.tool.tools_impl.knowledge import RETRIEVAL_TOOL_NAMES

# 单次预算的反事实口径：把预算放大到这个值，问"若没有字符上限会返回什么"。
BIG_CHARS = 10**9

DASH = "--"


# ---------------------------------------------------------------------------
# 一、录制 -> 视图
# ---------------------------------------------------------------------------


@dataclass
class TurnView:
    case_id: str
    turn_idx: int
    query: str
    answer: str
    tool_chars: int | None          # 本轮工具输出字符；有任何一条缺 chars_count 就是 None
    rounds: int                     # 带 tool_calls 的 LLM 调用次数
    input_tokens: list[int]         # 本轮每个 LLM 调用的输入 token（缺失的已剔除）
    llm_calls: int                  # 本轮 LLM 调用总数（含没有 token 的）
    occurrences: list[str]          # **按调用顺序**累计的 chunk_id（含重复；采集层去重前的口径）
    injected_ids: list[str]         # 录制里的注入集合（已去重）
    injected_texts: list[str]
    atoms: list[str]                # 该轮 must_contain + must_contain_any
    finish_reason: str | None


@dataclass
class CallView:
    case_id: str
    turn_idx: int
    span_idx: int
    tool: str
    params: dict
    injected_ids: list[str]
    chars: int | None


def _tool_spans(turn) -> list[dict]:
    return [s for s in (turn.spans or []) if s.get("kind") == "tool"]


def _result(span: dict) -> dict:
    return (span.get("detail") or {}).get("tool_call_result") or {}


def iter_turns(run: RunRecord) -> list[TurnView]:
    out: list[TurnView] = []
    for case in run.cases:
        snapshot = case.case or {}
        expects = snapshot.get("turns") or []
        for turn in case.turns:
            expect = expects[turn.turn_idx] if turn.turn_idx < len(expects) else {}
            chars: int | None = 0
            occurrences: list[str] = []
            for span in _tool_spans(turn):
                res = _result(span)
                if res.get("chars_count") is None:
                    chars = None
                elif chars is not None:
                    chars += res["chars_count"]
                if not res.get("deduped"):
                    occurrences.extend((res.get("structured") or {}).get("chunk_ids") or [])
            rounds = sum(
                1
                for s in (turn.spans or [])
                if s.get("kind") == "llm" and (s.get("detail") or {}).get("tool_calls")
            )
            out.append(
                TurnView(
                    case_id=str(snapshot.get("id") or ""),
                    turn_idx=turn.turn_idx,
                    query=turn.query,
                    answer=turn.answer or "",
                    tool_chars=chars,
                    rounds=rounds,
                    input_tokens=[
                        s["input_tokens"]
                        for s in (turn.spans or [])
                        if s.get("kind") == "llm" and s.get("input_tokens")
                    ],
                    llm_calls=sum(1 for s in (turn.spans or []) if s.get("kind") == "llm"),
                    occurrences=occurrences,
                    injected_ids=list(turn.injected_chunk_ids or []),
                    injected_texts=list(turn.injected_chunk_texts or []),
                    atoms=list(expect.get("must_contain") or [])
                    + list(expect.get("must_contain_any") or []),
                    finish_reason=turn.finish_reason,
                )
            )
    return out


def iter_calls(run: RunRecord) -> list[CallView]:
    out: list[CallView] = []
    for case in run.cases:
        cid = str((case.case or {}).get("id") or "")
        for turn in case.turns:
            for idx, span in enumerate(turn.spans or []):
                if span.get("kind") != "tool":
                    continue
                req = (span.get("detail") or {}).get("tool_call_request") or {}
                res = _result(span)
                try:
                    params = json.loads(req.get("params") or "{}")
                except json.JSONDecodeError:
                    params = {}
                out.append(
                    CallView(
                        case_id=cid,
                        turn_idx=turn.turn_idx,
                        span_idx=idx,
                        tool=str(req.get("name") or ""),
                        params=params,
                        injected_ids=list((res.get("structured") or {}).get("chunk_ids") or []),
                        chars=res.get("chars_count"),
                    )
                )
    return out


# ---------------------------------------------------------------------------
# 二、四层预算
# ---------------------------------------------------------------------------


@dataclass
class BudgetStats:
    calls_total: int
    single_chars: list[int]
    missing_single: int
    turns_total: int
    turn_chars: list[int]
    missing_turn: int
    max_input_tokens: int | None
    llm_calls: int
    missing_input: int
    rounds: list[int]
    finish_reasons: dict[str, int]


def budget_stats(turns: Sequence[TurnView], calls: Sequence[CallView]) -> BudgetStats:
    single = [c.chars for c in calls if c.chars is not None]
    turn_chars = [t.tool_chars for t in turns if t.tool_chars is not None]
    inputs = [tok for t in turns for tok in t.input_tokens]
    return BudgetStats(
        calls_total=len(calls),
        single_chars=single,
        missing_single=len(calls) - len(single),
        turns_total=len(turns),
        turn_chars=turn_chars,
        missing_turn=len(turns) - len(turn_chars),
        max_input_tokens=max(inputs) if inputs else None,
        llm_calls=sum(t.llm_calls for t in turns),
        missing_input=sum(1 for t in turns if not t.input_tokens),
        rounds=[t.rounds for t in turns],
        finish_reasons=_count(t.finish_reason for t in turns),
    )


def _count(items: Iterable) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        key = x if x is not None else "(None)"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def render_budget(s: BudgetStats) -> str:
    eff_l2 = settings.max_tool_chars - _reserve()
    lines = ["【四层预算】"]
    if s.single_chars:
        lines.append(
            f"  L1 单次工具输出（{settings.max_chars_per_tool_call}）: n={len(s.single_chars)} "
            f"median={st.median(s.single_chars):.0f} p90={_pct(s.single_chars, .9)} "
            f"max={max(s.single_chars)}"
        )
        cap = settings.max_chars_per_tool_call
        lines.append(
            f"     >=95% 上限 {sum(1 for x in s.single_chars if x >= cap * .95)} 次；"
            f"<20% 上限 {sum(1 for x in s.single_chars if x < cap * .2)} 次"
        )
    elif s.calls_total == 0:
        lines.append("  L1 单次工具输出: 不可得（本录制没有任何工具调用）")
    else:
        lines.append(f"  L1 单次工具输出: 不可得（{s.calls_total} 次调用全部缺 chars_count）")
    if s.missing_single:
        lines.append(f"     缺 chars_count：{s.missing_single} 次（不可得，不填 0）")

    if s.turn_chars:
        over_eff = sum(1 for x in s.turn_chars if x > eff_l2)
        over_hard = sum(1 for x in s.turn_chars if x > settings.max_tool_chars)
        lines.append(
            f"  L2 单轮累计（{settings.max_tool_chars}，收口保留 {_reserve()} → 有效 {eff_l2}）: "
            f"median={st.median(s.turn_chars):.0f} p90={_pct(s.turn_chars, .9)} max={max(s.turn_chars)}"
        )
        lines.append(f"     超有效上限 {over_eff} 轮；超硬上限 {over_hard} 轮")
    if s.missing_turn:
        lines.append(f"     缺 chars_count 的轮：{s.missing_turn}（不可得）")

    if s.max_input_tokens is None:
        lines.append("  L3 投影窗口: 不可得（本录制没有 input_tokens）")
    else:
        lines.append(
            f"  L3 投影窗口（max_prompt_chars={settings.max_prompt_chars}，"
            f"answer_turns={settings.answer_turns_projection}）: 最大单次 input_tokens={s.max_input_tokens}"
            f"（{s.llm_calls} 次 LLM 调用，{s.missing_input} 轮不可得）"
        )

    dist = _count(s.rounds)
    lines.append(
        f"  L4 工具轮数（max_tool_rounds={settings.max_tool_rounds}）: {dist}；"
        f">={settings.max_tool_rounds} 轮 {sum(1 for r in s.rounds if r >= settings.max_tool_rounds)}"
    )
    lines.append(f"  收口原因: {s.finish_reasons}")
    return "\n".join(lines)


def _reserve() -> int:
    # 与 loop.py 的常量同源；显式 import 而不是抄一个 15000
    from backend.agent.loop import WRAP_UP_RESERVE_CHARS

    return WRAP_UP_RESERVE_CHARS


def _pct(xs: Sequence[float], p: float) -> float:
    ordered = sorted(xs)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


# ---------------------------------------------------------------------------
# 三、单次截断（候选 vs 注入）
# ---------------------------------------------------------------------------


@dataclass
class TruncationStats:
    calls_checked: int
    calls_missing: int
    cand_chunks: int = 0
    inj_chunks: int = 0
    cand_chars: int = 0
    inj_chars: int = 0
    calls_with_drop: int = 0
    drop_ratios: list[float] = field(default_factory=list)
    atoms_only_dropped: list[tuple[str, int, str]] = field(default_factory=list)

    @property
    def dropped_chunks(self) -> int:
        return self.cand_chunks - self.inj_chunks

    @property
    def dropped_chars(self) -> int:
        return self.cand_chars - self.inj_chars


def truncation_stats(
    calls: Sequence[CallView],
    turns: Sequence[TurnView],
    candidate_fn: Callable[[CallView], list[tuple[str, str]]],
) -> TruncationStats:
    """`candidate_fn` 返回"若无字符预算会返回的 [(chunk_id, text)]"。

    做成参数的目的：B2 自证要能注入一个假候选集，否则自证就得依赖真实知识库，
    知识库一变自证就假红/假绿。
    """
    by_turn = {(t.case_id, t.turn_idx): t for t in turns}
    stats = TruncationStats(calls_checked=0, calls_missing=0)

    for call in calls:
        if call.tool not in RETRIEVAL_TOOL_NAMES:
            continue
        if call.chars is None:
            stats.calls_missing += 1
            continue
        stats.calls_checked += 1
        cands = candidate_fn(call)
        if not cands:
            continue
        injected = set(call.injected_ids)
        inj_text = "".join(txt for cid, txt in cands if cid in injected)
        dropped = [(cid, txt) for cid, txt in cands if cid not in injected]

        stats.cand_chunks += len(cands)
        stats.inj_chunks += len(call.injected_ids)
        stats.cand_chars += sum(len(txt) for _, txt in cands)
        stats.inj_chars += len(inj_text)
        if dropped:
            stats.calls_with_drop += 1
            stats.drop_ratios.append(len(dropped) / len(cands))

        turn = by_turn.get((call.case_id, call.turn_idx))
        if turn is None:
            continue
        present_elsewhere = norm(inj_text + "".join(turn.injected_texts))
        for atom in turn.atoms:
            a = norm(atom)
            if a and a in norm("".join(txt for _, txt in dropped)) and a not in present_elsewhere:
                stats.atoms_only_dropped.append((call.case_id, call.turn_idx, atom))
    return stats


def render_truncation(s: TruncationStats) -> str:
    lines = ["【单次截断（候选 = 同参数 + 预算 1e9）】"]
    if s.calls_checked == 0:
        lines.append("  没有可检查的检索调用（或全部缺 chars_count）")
        return "\n".join(lines)
    lines.append(f"  检查检索调用 {s.calls_checked} 次；缺 chars_count {s.calls_missing} 次")
    lines.append(
        f"  候选片段 {s.cand_chunks} → 注入 {s.inj_chunks}"
        f"（丢 {s.dropped_chunks}，{_ratio(s.dropped_chunks, s.cand_chunks)}）"
    )
    lines.append(
        f"  候选正文 {s.cand_chars} 字符 → 注入 {s.inj_chars}"
        f"（丢 {s.dropped_chars}，{_ratio(s.dropped_chars, s.cand_chars)}）"
    )
    lines.append(f"  至少丢 1 段的调用 {s.calls_with_drop}/{s.calls_checked}")
    if s.drop_ratios:
        lines.append(
            f"  每次丢的比例 median={st.median(s.drop_ratios):.0%} "
            f"p90={_pct(s.drop_ratios, .9):.0%}"
        )
    lines.append(f"  答案原子只出现在丢弃集里：{len(s.atoms_only_dropped)}")
    for row in s.atoms_only_dropped[:10]:
        lines.append(f"    - {row[0]}:t{row[1]} {row[2]!r}")
    return "\n".join(lines)


def _ratio(a: int, b: int) -> str:
    return "--" if not b else f"{a / b:.0%}"


def default_candidate_fn(call: CallView) -> list[tuple[str, str]]:
    """按录制参数重跑检索，预算放大。走的是与工具层同一组函数（不猜工具怎么调）。"""
    from backend.knowledge.retrieval import (
        resolve_doc_id,
        retrieve_chunks,
        retrieve_chunks_in_doc,
        search_chunks,
    )

    if call.tool == "search_knowledge":
        chunks = search_chunks(
            [call.params.get("query", "")],
            top_n_docs=settings.chunk_search_top_n_docs,
            top_k_chunks=settings.chunk_search_per_doc,
            max_chars=BIG_CHARS,
        )
    elif call.tool == "retrieval_in_document":
        resolved, _ = resolve_doc_id(call.params.get("doc_id", ""))
        if resolved is None:
            return []
        chunks = retrieve_chunks_in_doc(
            call.params.get("retrieval_texts") or [], resolved, max_chars=BIG_CHARS
        )
    elif call.tool == "retrieval_among_document":
        ids = []
        for raw in call.params.get("doc_ids") or []:
            resolved, _ = resolve_doc_id(raw)
            if resolved:
                ids.append(resolved)
        if not ids:
            return []
        chunks = retrieve_chunks(
            call.params.get("retrieval_text", ""), list(dict.fromkeys(ids)), max_chars=BIG_CHARS
        )
    else:
        return []
    return [(c.chunk_id, c.text) for c in chunks]


# ---------------------------------------------------------------------------
# 四、同轮重复与跨轮重发
# ---------------------------------------------------------------------------


@dataclass
class DuplicateStats:
    occurrences: int
    unique: int
    turns_with_dup: list[tuple[str, int, int, int]]   # (case, turn, occ, uniq)
    turns_total: int
    cache_ratio: list[float]
    resend: list[tuple[str, int, int, int]]           # (case, 上一轮字符, 本轮 LLM 调用, 重发下界)

    @property
    def dup(self) -> int:
        return self.occurrences - self.unique


def duplicate_stats(turns: Sequence[TurnView]) -> DuplicateStats:
    occurrences = unique = 0
    dup_turns: list[tuple[str, int, int, int]] = []
    cache: list[float] = []
    for t in turns:
        if not t.occurrences:
            continue
        occurrences += len(t.occurrences)
        unique += len(set(t.occurrences))
        if len(t.occurrences) > len(set(t.occurrences)):
            dup_turns.append((t.case_id, t.turn_idx, len(t.occurrences), len(set(t.occurrences))))

    # prompt cache 需要 span 级数据，TurnView 里没有；从 run 里另取（见 duplicate_stats_from_run）
    resend: list[tuple[str, int, int, int]] = []
    by_case: dict[str, list[TurnView]] = {}
    for t in turns:
        by_case.setdefault(t.case_id, []).append(t)
    for cid, ts in by_case.items():
        ts = sorted(ts, key=lambda x: x.turn_idx)
        for prev, cur in zip(ts, ts[1:]):
            if prev.tool_chars is None:
                continue
            # 用 llm_calls（含没有 token 的调用），不要用"有 input_tokens 的调用数"：
            # 后者在旧录制上会少算，把"重发下界"算成比真实更小。
            n_llm = cur.llm_calls
            if n_llm:
                resend.append((cid, prev.tool_chars, n_llm, prev.tool_chars * n_llm))
    return DuplicateStats(
        occurrences=occurrences,
        unique=unique,
        turns_with_dup=dup_turns,
        turns_total=len(turns),
        cache_ratio=cache,
        resend=resend,
    )


def cache_ratios(run: RunRecord) -> list[float]:
    out: list[float] = []
    for case in run.cases:
        for turn in case.turns:
            for span in turn.spans or []:
                if span.get("kind") != "llm":
                    continue
                i, c = span.get("input_tokens"), span.get("cached_tokens")
                if i and c is not None:
                    out.append(c / i)
    return out


def render_duplicates(s: DuplicateStats) -> str:
    lines = ["【同轮重复 / 跨轮重发】"]
    lines.append(
        f"  同轮注入 {s.occurrences}，唯一 {s.unique}，重复 {s.dup}"
        f"（{_ratio(s.dup, s.occurrences)}）；有重复的轮 {len(s.turns_with_dup)}/{s.turns_total}"
    )
    for cid, idx, occ, uniq in sorted(s.turns_with_dup, key=lambda x: x[2] - x[3], reverse=True)[:5]:
        lines.append(f"    - {cid}:t{idx} 注入 {occ} 唯一 {uniq}")
    if s.resend:
        lines.append("  跨轮重发（上一轮工具字符 × 本轮 LLM 调用数，近似下界）：")
        for cid, chars, n, total in sorted(s.resend, key=lambda x: x[3], reverse=True):
            lines.append(f"    - {cid}: 上轮 {chars} 字符 × {n} 次调用 ≈ {total}")
    if s.cache_ratio:
        lines.append(
            f"  prompt cache 命中率: n={len(s.cache_ratio)} median={st.median(s.cache_ratio):.0%} "
            f"p10={_pct(s.cache_ratio, .1):.0%} p90={_pct(s.cache_ratio, .9):.0%}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 五、投影层模拟（用真实的 build_message）
# ---------------------------------------------------------------------------


@dataclass
class GroupSpec:
    """一个"用户轮"的投影素材：查询、答案、每轮工具输出字符、该轮证据里在案的原子。"""

    query: str
    answer: str
    tool_chars: list[int]
    atoms: list[str] = field(default_factory=list)


@dataclass
class ProjectionResult:
    answer_turns: int
    max_prompt_chars: int
    groups_total: int
    groups_kept: int
    chars_kept: int
    chars_total: int
    latest_kept: bool
    atoms_lost: list[str]

    @property
    def chars_dropped(self) -> int:
        return self.chars_total - self.chars_kept


def _build_group_messages(idx: int, spec: GroupSpec) -> list[ChatMessage]:
    """把一组展开成 user → assistant(tool_calls) → tool* → assistant(answer)。

    tool 消息的正文用 `x` 补齐到录像里的 `chars_count`：投影层只按长度裁剪，
    内容不影响结论；原子的归属另外用 GroupSpec 记，不从正文反解析。
    """
    msgs: list[ChatMessage] = [UserMessage(content=spec.query)]
    calls = [ToolCall(id=f"c{idx}-{j}", name="search_knowledge", arguments="{}") for j in range(len(spec.tool_chars))]
    if calls:
        msgs.append(AssistantMessage(content="", tool_calls=calls))
        for j, n in enumerate(spec.tool_chars):
            msgs.append(ToolMessage(tool_call_id=f"c{idx}-{j}", content="x" * max(0, n)))
    msgs.append(AssistantMessage(content=spec.answer, tool_calls=[]))
    return msgs


def projection_stats(
    specs: Sequence[GroupSpec],
    *,
    answer_turns: int,
    max_prompt_chars: int,
    max_total_tool_chars: int | None = None,
) -> ProjectionResult:
    from backend.conversation.projection import HistoryPolicy, build_message

    policy = HistoryPolicy(
        answer_turns=answer_turns,
        max_prompt_chars=max_prompt_chars,
        max_total_tool_chars=(
            settings.max_tool_chars_projection if max_total_tool_chars is None else max_total_tool_chars
        ),
    )
    messages: list[ChatMessage] = []
    owner: dict[int, int] = {}
    for idx, spec in enumerate(specs):
        for m in _build_group_messages(idx, spec):
            messages.append(m)
            owner[id(m)] = idx

    projected = build_message(messages=messages, policy=policy)
    kept = {owner[id(m)] for m in projected if id(m) in owner}

    # 原子只有在"所有包含它的组都被丢掉"时才算丢失（同一段证据可能在后续轮被重新检索到）
    atom_groups: dict[str, set[int]] = {}
    for idx, spec in enumerate(specs):
        for atom in spec.atoms:
            a = norm(atom)
            if a:
                atom_groups.setdefault(a, set()).add(idx)
    lost = [a for a, groups in atom_groups.items() if groups.isdisjoint(kept)]

    chars_total = sum(len(m.content or "") for m in messages)
    chars_kept = sum(len(m.content or "") for m in projected)
    return ProjectionResult(
        answer_turns=answer_turns,
        max_prompt_chars=max_prompt_chars,
        groups_total=len(specs),
        groups_kept=len(kept),
        chars_kept=chars_kept,
        chars_total=chars_total,
        latest_kept=(len(specs) - 1) in kept,
        atoms_lost=lost,
    )


def render_projection(results: Sequence[ProjectionResult], note: str = "") -> str:
    lines = ["【投影裁剪（真实 build_message）】"]
    if note:
        lines.append(f"  {note}")
    head = f"  {'answer_turns':>12} {'prompt上限':>10} {'保留组':>6} {'保留字符':>9} {'丢弃字符':>9} {'最新组'} {'丢原子':>6}"
    lines.append(head)
    for r in results:
        lines.append(
            f"  {r.answer_turns:>12} {r.max_prompt_chars:>10} {r.groups_kept:>6}/{r.groups_total:<3}"
            f" {r.chars_kept:>9} {r.chars_dropped:>9} "
            f"{'是' if r.latest_kept else '否':>4} {len(r.atoms_lost):>6}"
        )
    for r in results:
        if r.atoms_lost:
            preview = "、".join(r.atoms_lost[:3])
            lines.append(f"    answer_turns={r.answer_turns}/上限={r.max_prompt_chars} 丢失原子示例：{preview}")
    return "\n".join(lines)


def specs_from_run(run: RunRecord, groups: int = 8) -> tuple[list[GroupSpec], str]:
    """把录制里的多轮轮次接成一条长历史，用于观察"按长度/组数裁剪"会丢什么。

    语义不连续（不同用例的轮次被接在一起），所以只用来量**机制**，不用于结论性的
    A/B；真实的长对话要等 D1 的新用例跑出来。
    """
    turns = iter_turns(run)
    by_case: dict[str, list[TurnView]] = {}
    for t in turns:
        by_case.setdefault(t.case_id, []).append(t)
    multi = {cid: ts for cid, ts in by_case.items() if len(ts) > 1}
    pool = [t for ts in multi.values() for t in ts]
    if not pool:
        return [], "本录制没有多轮用例，投影模拟跳过"

    specs: list[GroupSpec] = []
    i = 0
    while len(specs) < groups:
        t = pool[i % len(pool)]
        present = norm("".join(t.injected_texts))
        specs.append(
            GroupSpec(
                query=t.query,
                answer=t.answer,
                tool_chars=[t.tool_chars or 0],
                atoms=[a for a in t.atoms if norm(a) and norm(a) in present],
            )
        )
        i += 1
    note = (
        f"合成口径：从 {len(multi)} 条多轮用例（共 {len(pool)} 轮）里取 {len(specs)} 轮接成历史；"
        "语义不连续，仅用于量裁剪机制"
    )
    return specs, note


# ---------------------------------------------------------------------------
# 六、B2 自证：5 条合成断言（不读录制、不读知识库）
# ---------------------------------------------------------------------------


def _synthetic_turn(case_id: str, idx: int, chars: int, occ: list[str], atoms: list[str]) -> TurnView:
    return TurnView(
        case_id=case_id,
        turn_idx=idx,
        query="q",
        answer="a",
        tool_chars=chars,
        rounds=1,
        input_tokens=[100],
        llm_calls=1,
        occurrences=occ,
        injected_ids=list(dict.fromkeys(occ)),
        injected_texts=[],
        atoms=atoms,
        finish_reason="no_tool_calls",
    )


def selfcheck() -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    # 1) 预算：两条调用 6000/1000、一轮 7000；chars_count 缺失的调用必须计入"不可得"而不是 0
    t = _synthetic_turn("c", 0, 7000, [], [])
    calls = [
        CallView("c", 0, 0, "search_knowledge", {}, [], 6000),
        CallView("c", 0, 1, "search_knowledge", {}, [], 1000),
        CallView("c", 0, 2, "search_knowledge", {}, [], None),
    ]
    s = budget_stats([t], calls)
    out.append(
        (
            "预算：单次/单轮求和正确，缺失字段不填 0",
            s.single_chars == [6000, 1000] and s.turn_chars == [7000] and s.missing_single == 1,
            f"single={s.single_chars} turn={s.turn_chars} missing={s.missing_single}",
        )
    )

    # 2) 截断：候选 3 段、注入 1 段 → 丢 2 段，字符差 = 被丢正文长度
    call = CallView("c", 0, 0, "search_knowledge", {}, ["a1"], 100)
    turn = _synthetic_turn("c", 0, 100, ["a1"], [])
    fake = lambda _call: [("a1", "A" * 10), ("a2", "B" * 20), ("a3", "C" * 30)]  # noqa: E731
    tr = truncation_stats([call], [turn], fake)
    out.append(
        (
            "截断：候选/注入/丢弃与字符差正确",
            tr.cand_chunks == 3 and tr.inj_chunks == 1 and tr.dropped_chunks == 2
            and tr.dropped_chars == 50 and tr.calls_with_drop == 1,
            f"cand={tr.cand_chunks} inj={tr.inj_chunks} drop_chars={tr.dropped_chars}",
        )
    )

    # 3) 重复：同轮 [a,b,a] → 出现 3、唯一 2、重复 1
    turn = _synthetic_turn("c", 0, 100, ["a", "b", "a"], [])
    du = duplicate_stats([turn])
    out.append(
        (
            "重复：按出现顺序算（不按已去重集合）",
            du.occurrences == 3 and du.unique == 2 and du.dup == 1 and len(du.turns_with_dup) == 1,
            f"occ={du.occurrences} uniq={du.unique} dup={du.dup}",
        )
    )

    # 4) 投影：8 组、每组 1000 字符 → answer_turns=2 只保留 3 组；最新组永远在
    specs = [GroupSpec(query=f"q{i}", answer=f"a{i}", tool_chars=[1000]) for i in range(8)]
    r2 = projection_stats(specs, answer_turns=2, max_prompt_chars=10**9)
    r6 = projection_stats(specs, answer_turns=6, max_prompt_chars=10**9)
    out.append(
        (
            "投影：answer_turns 决定保留组数，最新组永远保留",
            r2.groups_kept == 3 and r6.groups_kept == 7 and r2.latest_kept and r6.latest_kept,
            f"kept(2)={r2.groups_kept} kept(6)={r6.groups_kept} latest={r2.latest_kept}",
        )
    )

    # 5) 投影：被丢掉的那一组独占的原子必须报"丢失"；别的组也有的原子不算丢
    specs = [GroupSpec(query=f"q{i}", answer=f"a{i}", tool_chars=[1000]) for i in range(8)]
    specs[0].atoms = ["ONLY_IN_OLD", "SHARED"]
    specs[7].atoms = ["SHARED"]
    r = projection_stats(specs, answer_turns=2, max_prompt_chars=10**9)
    out.append(
        (
            "投影：原子丢失按'所有包含它的组都被丢'判定",
            r.atoms_lost == ["only_in_old"],
            f"lost={r.atoms_lost}",
        )
    )

    # 6) 解析层：带工具调用但缺 chars_count → 本轮 tool_chars 必须是 None（不可得），不是 0
    from eval.record import CaseRecord, RunRecord, TurnRecord

    run = RunRecord(
        run_id="synthetic",
        started_at="",
        meta={},
        cases=[
            CaseRecord(
                case={"id": "c", "turns": [{"must_contain": ["x"]}]},
                turns=[
                    TurnRecord(
                        turn_idx=0,
                        request_id="r",
                        query="q",
                        answer="a",
                        spans=[
                            {"kind": "tool", "detail": {"tool_call_result": {"chars_count": None, "structured": {}}}},
                            {"kind": "llm", "input_tokens": 100, "detail": {"tool_calls": [{"id": "c1"}]}},
                        ],
                    )
                ],
            )
        ],
    )
    tv = iter_turns(run)[0]
    bs = budget_stats([tv], [])
    out.append(
        (
            "解析层：缺 chars_count 的轮记不可得（None），不填 0",
            tv.tool_chars is None and bs.missing_turn == 1 and tv.rounds == 1 and tv.llm_calls == 1,
            f"tool_chars={tv.tool_chars} missing_turn={bs.missing_turn} rounds={tv.rounds}",
        )
    )
    return out


def render_selfcheck(results: Sequence[tuple[str, bool, str]]) -> str:
    lines = ["【自证（B2）】"]
    for name, ok, detail in results:
        lines.append(f"  [{' ok ' if ok else 'FAIL'}] {name}  ({detail})")
    passed = sum(1 for _, ok, _ in results if ok)
    lines.append(f"  {passed}/{len(results)} 通过")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 七、入口
# ---------------------------------------------------------------------------


def _arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.context",
        description="上下文账本：四层预算 / 单次截断 / 重复与重发 / 投影裁剪（只读录制，$0）",
    )
    p.add_argument("run", nargs="?", help="录制目录或 run.json")
    p.add_argument("--budget", action="store_true", help="四层预算占用与触顶")
    p.add_argument("--truncation", action="store_true", help="候选 vs 注入：单次预算丢了什么")
    p.add_argument("--duplicates", action="store_true", help="同轮重复 / 跨轮重发 / 缓存命中")
    p.add_argument("--projection", action="store_true", help="投影裁剪模拟（真实 build_message）")
    p.add_argument("--groups", type=int, default=8, help="投影模拟拼多少个历史组（默认 8）")
    p.add_argument("--selfcheck", action="store_true", help="B2 自证：5 条合成断言")
    p.add_argument("--json", default=None, metavar="PATH", help="另存一份 JSON 结果")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _arg_parser().parse_args(argv)

    if args.selfcheck:
        results = selfcheck()
        print(render_selfcheck(results))
        return 0 if all(ok for _, ok, _ in results) else 1

    if not args.run:
        _arg_parser().print_help()
        return 2

    run = load_run(args.run)
    turns = iter_turns(run)
    calls = iter_calls(run)
    payload: dict = {"run_id": run.run_id, "turns": len(turns), "calls": len(calls)}

    if args.budget:
        s = budget_stats(turns, calls)
        print(render_budget(s))
        payload["budget"] = {
            "single_calls": len(s.single_chars),
            "single_missing": s.missing_single,
            "single_max": max(s.single_chars) if s.single_chars else None,
            "turn_chars_max": max(s.turn_chars) if s.turn_chars else None,
            "turn_missing": s.missing_turn,
            "max_input_tokens": s.max_input_tokens,
            "rounds": _count(s.rounds),
            "finish_reasons": s.finish_reasons,
        }

    if args.truncation:
        s = truncation_stats(calls, turns, default_candidate_fn)
        print(render_truncation(s))
        payload["truncation"] = {
            "calls_checked": s.calls_checked,
            "calls_missing": s.calls_missing,
            "cand_chunks": s.cand_chunks,
            "inj_chunks": s.inj_chunks,
            "dropped_chunks": s.dropped_chunks,
            "cand_chars": s.cand_chars,
            "inj_chars": s.inj_chars,
            "dropped_chars": s.dropped_chars,
            "calls_with_drop": s.calls_with_drop,
            "atoms_only_dropped": s.atoms_only_dropped,
        }

    if args.duplicates:
        s = duplicate_stats(turns)
        s.cache_ratio = cache_ratios(run)
        print(render_duplicates(s))
        payload["duplicates"] = {
            "occurrences": s.occurrences,
            "unique": s.unique,
            "dup": s.dup,
            "turns_with_dup": len(s.turns_with_dup),
            "resend": s.resend,
            "cache_ratio_median": st.median(s.cache_ratio) if s.cache_ratio else None,
        }

    if args.projection:
        specs, note = specs_from_run(run, groups=args.groups)
        if not specs:
            print(f"【投影裁剪】{note}")
        else:
            results = [
                projection_stats(specs, answer_turns=k, max_prompt_chars=m)
                for k, m in [(6, 102400), (2, 102400), (0, 102400), (6, 60000), (6, 30000)]
            ]
            print(render_projection(results, note))
            payload["projection"] = [
                {
                    "answer_turns": r.answer_turns,
                    "max_prompt_chars": r.max_prompt_chars,
                    "groups_kept": r.groups_kept,
                    "groups_total": r.groups_total,
                    "chars_kept": r.chars_kept,
                    "chars_dropped": r.chars_dropped,
                    "latest_kept": r.latest_kept,
                    "atoms_lost": r.atoms_lost,
                }
                for r in results
            ]

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[context] 产物：{p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
