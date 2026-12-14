"""离线检索基准（W1）：把"检索"这一个部件从端到端链路里摘出来单独测。

零 LLM、零网络、秒级、确定性。**只测量，不修理** —— 它不改 backend 的任何行为，
跑完之后系统应当一点没变（这正是它的验收标准之一）。

八阶段流程
----------
    阶段 0  CLI 参数
              │
    阶段 1  加载考题        load_cases → select_cases → validate_cases → cases_hash
              │
    阶段 2  建片段台账      build_ledger（独立重新分块，不复用生产索引）
              │              └─ validate_ledger：chunk_id 不变式 / seq 连续 /
              │                 锚点可达 / doc_chars 交叉校验
              │
    阶段 3  构造输入 ──┬─ 3-A 回放（P0）：录制里模型真实用过的参数
              │        └─ 3-B 探针：P1 原句 / P2 手写探针 / P3 二跳词
              │
    阶段 4  跑检索        可插拔 Retriever：(queries, k) -> 有序 Hit 列表
              │             doc_level / chunk_global / two_stage_nav / rrf
              │
    阶段 5  判定          ★ judge_turn（eval/bench_core.py）—— 你写这里
              │
    阶段 6  聚合          按 category × k；跳过 None 但打印分母
              │
    阶段 7  输出          终端报告 + eval/bench/<hash>.<mode>.<input>.json + --diff
              │
    阶段 8  自检          台账不变式 / 回放 / 确定性 / 已知失败可见 / round-trip

两条纪律（写进注释比写进文档有用）
----------------------------------
1. **离线不是线上。** 线上模型自己挑关键词、可多轮换词；离线只有一次检索。
   所以离线数字是**下界**，绝对值不可与线上比，只能比"同一批用例上的改前/改后"。
2. **先证明量具准，再信数字。** 阶段 8 的 round-trip 用录制里的 injected_chunk_ids
   喂判定，结果必须与 eval.metrics.judge 逐轮相等 —— 那是"我用同一把尺子"的唯一凭证。

常用命令
--------
    python -m eval.retrieval_bench                                  # 只建台账，看体检数字
    python -m eval.retrieval_bench --mode replay --run run_dir/c5c44bed
    python -m eval.retrieval_bench --mode probe --input p1 --retriever chunk_global
    python -m eval.retrieval_bench --mode selfcheck --run run_dir/c5c44bed
    python -m eval.retrieval_bench --show-scores hop-utility-bind-to-zero-shadow-rain-01
    python -m eval.retrieval_bench --diff eval/bench/A.json eval/bench/B.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

from backend.config import settings
from eval.bench_core import (
    BM25_B,
    BM25_K1,
    KS,
    ChunkLedger,
    Hit,
    RetrieverSpec,
    Summary,
    TurnScore,
    TurnTarget,
    _tokenize_uni_bi,
    aggregate,
    build_ledger,
    build_probe_items,
    check_replay,
    group_by_category,
    judge_turn,
    load_replay_calls,
    load_targets,
    make_retrievers,
    probe_coverage,
    selfcheck_allow_more,
    probe_hop_reachability,
    suggest_doc_ids,
    target_from_snapshot,
    validate_ledger,
)
from backend.knowledge.retrieval import tokenize as backend_tokenize
from eval.case import Case, cases_hash, load_cases, validate_cases
from eval.record import build_meta, load_run
from eval.runner import select_cases

# 检索侧的两个旋钮。它们会进产物快照 —— 不进快照，两周后就解释不清
# "为什么两次 run 不一样"（001 §5 已经吃过一次亏）。
CHUNK_MIN_SCORE = 0.0
NAV_DOCS = 3

# 报告里显示锚点列的 k（全显示会把表拉得太宽）。
ANCHOR_KS = (5, 20)

# 已知失败（002 §4.2）：自检用的小夹具，不是指标。
# 三个字段 = 用例 id / 第二跳本该取到却漏掉的文档 / 从第一跳文档里能学到的技能名。
# 这两轮的共同病因是"用一个技能名反查它属于哪篇文档"，而目录索引里没有那些技能名。
KNOWN_FAILURE_HOPS = (
    ("hop-utility-bind-to-zero-shadow-rain-01", "skill_zero", "Shadow Rain"),
    ("hop-blackmage-origin-bind-to-zero-01", "skill_zero", "Shadow Rain"),
)


# ---------------------------------------------------------------------------
# 阶段 0：CLI
# ---------------------------------------------------------------------------


def _arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.retrieval_bench",
        description="离线检索基准：零 LLM / 不联网 / 秒级 / 确定性。",
    )
    parser.add_argument(
        "--mode",
        choices=["ledger", "replay", "probe", "selfcheck", "parity"],
        default="ledger",
        help="ledger=只建台账（默认）；replay=回放校验；probe=跑探针检索；"
             "selfcheck=自检；parity=生产函数 vs bench 变体的搬运校验",
    )
    parser.add_argument(
        "--case", action="append", default=None, metavar="CASE_ID",
        help="只测指定 case id（可重复传，与 --pattern/--limit 叠加）",
    )
    parser.add_argument(
        "--pattern", default=None, metavar="GLOB",
        help="用例文件 glob，默认 eval/case/*.jsonl",
    )
    parser.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="最多取前 N 条用例（按加载顺序）",
    )
    parser.add_argument(
        "--run", default=None, metavar="DIR",
        help="录制目录（replay / selfcheck 用），如 run_dir/c5c44bed",
    )
    parser.add_argument(
        "--input", choices=["p1", "p2", "p3"], default="p1",
        help="探针输入路径：p1 原句 / p2 手写探针 / p3 二跳词",
    )
    parser.add_argument(
        "--probe", default=None, metavar="FILE",
        help="探针文件（--input p2/p3 需要），如 eval/bench/probe.jsonl",
    )
    parser.add_argument(
        "--retriever", action="append", default=None, metavar="NAME",
        help="只跑指定检索器（可重复传）；默认全部",
    )
    parser.add_argument(
        "--heading-alpha", action="append", type=float, default=None, metavar="A",
        help="W3-b：注册标题加权变体，可重复传做 α 扫描（如 --heading-alpha 0.5 "
             "--heading-alpha 1 --heading-alpha 2）；不给则不注册",
    )
    parser.add_argument(
        "--retriever-a", default=None, metavar="NAME",
        help="parity 模式的左边（默认 backend_search，即生产函数）",
    )
    parser.add_argument(
        "--retriever-b", default=None, metavar="NAME",
        help="parity 模式的右边（默认按 settings.heading_alpha 选 chunk_global_heading_a<α>）",
    )
    parser.add_argument(
        "--ignore-chars", action="store_true",
        help="replay 只比 id（chunk_ids/boss_ids）、不比字符数。"
             "用于**有意改了输出格式**的改动（如片段头加 #chunk_id）："
             "证据集合一个没变就说明行为没变，字符数变化只是格式的必然结果",
    )
    parser.add_argument(
        "--allow-more", action="store_true",
        help="replay 超集模式：旧录制的 chunk_ids 必须是有序前缀，允许尾部多出片段。"
             "用于**预期会多装证据**的改动（C1 片段头缩短 / C3 尾段索引化）："
             "既有片段一个不能丢、顺序不能变；字符数必然变，故隐含 --ignore-chars。"
             "自证：--mode selfcheck 里的 allow_more 行",
    )
    parser.add_argument(
        "--out-dir", default="./bench_out", metavar="DIR",
        help="产物根目录（默认 ./bench_out，已 gitignore）",
    )
    parser.add_argument(
        "--show-scores", default=None, metavar="CASE_ID",
        help="打印该用例的检索排名明细（看清 BM25 分数长什么样）",
    )
    parser.add_argument(
        "--top-n", type=int, default=10, metavar="N",
        help="--show-scores 显示前 N 名（默认 10）",
    )
    parser.add_argument(
        "--diff", nargs=2, default=None, metavar=("A", "B"),
        help="对比两份产物：python -m eval.retrieval_bench --diff A.json B.json",
    )
    return parser


# ---------------------------------------------------------------------------
# 阶段 1：加载考题
# ---------------------------------------------------------------------------


def prepare_cases(args: argparse.Namespace) -> list[Case]:
    loaded = load_cases(args.pattern) if args.pattern else load_cases()
    cases, unmatched = select_cases(loaded, case_ids=args.case, limit=args.limit)

    if unmatched:
        print(f"[WARN] --case 里有 {len(unmatched)} 个 id 没匹配到：{unmatched}")
    if not cases:
        sample = ", ".join(sorted(c.id for c in loaded)[:8])
        print(
            f"选中的用例数为 0（可用 case 共 {len(loaded)} 条）。"
            f"检查 --case 的拼写 / --pattern / --limit；例如：{sample} ..."
        )
        raise SystemExit(2)
    if len(cases) < len(loaded):
        print(f"用例筛选：{len(cases)}/{len(loaded)} 条")
        print("[WARN] 这是子集：总体均值不能与全量 run 直接对比（逐轮明细仍可比）")

    problems = validate_cases(cases)
    if problems:
        print(f"评测集非法，共 {len(problems)} 个问题：")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    return cases


# ---------------------------------------------------------------------------
# 阶段 2：建台账（含闸门）
# ---------------------------------------------------------------------------


def load_ledger(cases: Sequence[Case]) -> tuple[ChunkLedger, list[TurnTarget]]:
    targets = load_targets(cases)
    ledger = build_ledger([a for t in targets for a in t.anchors])

    fatal, warnings = validate_ledger(ledger, targets)
    st = ledger.stats
    print(
        f"[ledger] 文档 {st.docs}（无正文 {len(st.no_text)}）  片段 {st.chunks}  "
        f"锚点 {len(ledger.anchors)}"
        f"（OK {st.anchors_ok} / STRADDLE {st.anchors_straddle}"
        f" / UNREACHABLE {st.anchors_unreachable}）"
        f"  构建 {st.build_s:.2f}s"
    )
    if fatal:
        print(f"[ledger] 校验失败，共 {len(fatal)} 个问题：")
        for p in fatal:
            print("  -", p)
        raise SystemExit(1)
    print(f"[ledger] 交叉校验 doc_chars：{len(ledger.docs)}/{len(ledger.docs)} 一致 ✅")
    for w in warnings:
        print(f"[ledger][WARN] {w}")
    return ledger, targets


# ---------------------------------------------------------------------------
# 阶段 6：报告渲染
# ---------------------------------------------------------------------------


def _fmt(v: float | None) -> str:
    return "--" if v is None else f"{v:.2f}"


def _row(label: str, s: Summary, ks: Sequence[int], chunk_granularity: bool) -> str:
    cells = f"{label:<16}{s.n:>4}{s.skipped:>5}"
    for k in ks:
        cells += f"{_fmt(s.doc_recall.get(k)):>8}"
    cells += f"{_fmt(s.mrr):>8}"
    if chunk_granularity:
        for k in ANCHOR_KS:
            if k in ks:
                cells += f"{_fmt(s.anchor_hit.get(k)):>8}"
    return cells


def render_retriever(
    name: str,
    spec: RetrieverSpec,
    scores: Sequence[TurnScore],
    per_cat: dict[str, Summary],
    overall: Summary,
    ks: Sequence[int],
) -> None:
    print(
        f"\n[retriever] {name}  granularity={spec.granularity}  tokenizer={spec.tokenizer}"
    )
    if name == "doc_level":
        print("  ⚠️ doc_level 是**候选方案**，不是现状：线上选文档靠模型读 sub_catalog，无法离线复现")
    if name == "two_stage_nav":
        print(
            f"  ⚠️ 含 retrieve_chunks 的「每篇至少一段」兜底，anchor_hit 偏高；"
            f"候选文档已压到 {NAV_DOCS} 篇，否则会低估粗搜的收益"
        )
    if name == "in_doc" or name.startswith("in_doc_heading_"):
        print("  · 固定 top-1 文档后的**篇内**排序（生产 retrieval_in_document 的形态）")
    if "heading" in name:
        print("  · 标题命中加成：score × (1 + α × 标题命中率)，用 --heading-alpha 指定 α")

    header = f"{'category':<16}{'n':>4}{'skip':>5}"
    header += "".join(f"{'R@' + str(k):>8}" for k in ks)
    header += f"{'MRR':>8}"
    if spec.granularity == "chunk":
        header += "".join(f"{'A@' + str(k):>8}" for k in ANCHOR_KS if k in ks)
    print(header)
    print("-" * len(header))
    for cat in sorted(per_cat):
        print(_row(cat, per_cat[cat], ks, spec.granularity == "chunk"))
    print(_row("OVERALL", overall, ks, spec.granularity == "chunk"))

    if spec.granularity == "chunk":
        print("--- 期望文档名次分布（问题在召回还是排序，看这一列）---")
        for cat in sorted(per_cat):
            b = per_cat[cat].rank_buckets()
            line = "  ".join(f"{k}:{v}" for k, v in b.items())
            print(f"  {cat:<16}{line}")
        print(f"  {'OVERALL':<16}" + "  ".join(f"{k}:{v}" for k, v in overall.rank_buckets().items()))


# ---------------------------------------------------------------------------
# 阶段 4 + 5：跑检索、判定
# ---------------------------------------------------------------------------


def evaluate(
    ledger: ChunkLedger,
    spec: RetrieverSpec,
    items: Sequence,
    ks: Sequence[int],
) -> tuple[list[TurnScore], dict[str, Summary], Summary]:
    """对一批输入跑一个检索器，并逐轮判定。

    检索只跑**一次**（k 取 max(ks)），然后由 judge_turn 切片出所有 k ——
    不要对每个 k 重跑检索。
    """
    kmax = max(ks)
    scores: list[TurnScore] = []
    for item in items:
        target: TurnTarget = item.target
        if not target.scored:
            # 负样本 / 无检索断言的轮：显式跳过并计数，不能静默丢
            scores.append(
                TurnScore(
                    case_id=target.case_id,
                    category=target.category,
                    turn_idx=target.turn_idx,
                    retriever=spec.name,
                    granularity=spec.granularity,
                    skipped=target.skip_reason,
                )
            )
            continue

        hits = spec.fn(item.queries, kmax)
        score = judge_turn(ledger, target, hits, ks, granularity=spec.granularity)

        # 身份字段由调用方兜底覆盖：judge_turn 只该关心指标，
        # 忘了填 case_id 不会让报告错位。
        score.case_id = target.case_id
        score.category = target.category
        score.turn_idx = target.turn_idx
        score.retriever = spec.name
        score.granularity = spec.granularity
        scores.append(score)

    return scores, group_by_category(scores, ks), aggregate(scores, ks)


def _select_retrievers(
    all_specs: dict[str, RetrieverSpec], names: Sequence[str] | None
) -> dict[str, RetrieverSpec]:
    if not names:
        return all_specs
    unknown = [n for n in names if n not in all_specs]
    if unknown:
        raise SystemExit(f"未知的 --retriever：{unknown}（可用：{sorted(all_specs)}）")
    return {n: all_specs[n] for n in names}


# ---------------------------------------------------------------------------
# 阶段 7：产物
# ---------------------------------------------------------------------------


def params_snapshot(retrievers: dict[str, RetrieverSpec] | None = None) -> dict:
    """检索侧参数快照。

    eval.record.SNAPSHOT_SETTINGS 已经含 chunk_min/max_chars、chunk_top_k、
    knowledge_max_chars、retrieval_top_docs —— 这里补的是**基准特有**的旋钮。

    分词器**不在这里写单个值**：同一次 run 里可能同时有单字基线与 bigram 变体，
    写一个全局值会撒谎。逐检索器的分词器记在 `retrievers.<name>.tokenizer`，
    这里只放一份方便读的映射。
    """
    snap = {
        "chunk_min_chars": settings.chunk_min_chars,
        "chunk_max_chars": settings.chunk_max_chars,
        "chunk_top_k": settings.chunk_top_k,
        "knowledge_max_chars": settings.knowledge_max_chars,
        "retrieval_top_docs": settings.retrieval_top_docs,
        "knowledge_pool_max_docs": settings.knowledge_pool_max_docs,
        "bm25": {"k1": BM25_K1, "b": BM25_B},
        "ks": list(KS),
        "chunk_min_score": CHUNK_MIN_SCORE,
        "nav_docs": NAV_DOCS,
    }
    if retrievers:
        snap["tokenizers"] = {name: spec.tokenizer for name, spec in retrievers.items()}
    return snap


def _summary_json(s: Summary, ks: Sequence[int]) -> dict:
    return {
        "n": s.n,
        "skipped": s.skipped,
        "doc_recall": {str(k): s.doc_recall.get(k) for k in ks},
        "doc_n": {str(k): s.doc_n.get(k) for k in ks},
        "perfect": {str(k): s.perfect.get(k) for k in ks},
        "anchor_hit": {str(k): s.anchor_hit.get(k) for k in ks},
        "anchor_n": {str(k): s.anchor_n.get(k) for k in ks},
        "any_hit": {str(k): s.any_hit.get(k) for k in ks},
        "mrr": s.mrr,
        "mrr_n": s.mrr_n,
        "rank_buckets": s.rank_buckets(),
    }


def _score_json(s: TurnScore, ks: Sequence[int]) -> dict:
    return {
        "case_id": s.case_id,
        "category": s.category,
        "turn_idx": s.turn_idx,
        "skipped": s.skipped,
        "doc_recall": {str(k): s.doc_recall.get(k) for k in ks},
        "perfect": {str(k): s.perfect.get(k) for k in ks},
        "anchor_hit": {str(k): s.anchor_hit.get(k) for k in ks},
        "any_hit": {str(k): s.any_hit.get(k) for k in ks},
        "mrr": s.mrr,
        "first_rank": {d: r for d, r in sorted(s.first_rank.items())},
    }


def build_product(
    *,
    mode: str,
    input_kind: str,
    cases: Sequence[Case],
    ledger: ChunkLedger,
    results: dict[str, tuple[RetrieverSpec, list[TurnScore], dict[str, Summary], Summary]],
    ks: Sequence[int],
    params_extra: dict | None = None,
) -> dict:
    st = ledger.stats
    params = params_snapshot({name: r[0] for name, r in results.items()})
    if params_extra:
        params.update(params_extra)
    return {
        "bench_version": 1,
        "mode": mode,
        "input": input_kind,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": build_meta(list(cases)),
        "params": params,
        "ledger": {
            "docs": st.docs,
            "chunks": st.chunks,
            "no_text": list(st.no_text),
            "anchors": {
                "ok": st.anchors_ok,
                "straddle": st.anchors_straddle,
                "unreachable": st.anchors_unreachable,
            },
        },
        "retrievers": {
            name: {
                "granularity": spec.granularity,
                "tokenizer": spec.tokenizer,
                "overall": _summary_json(overall, ks),
                "by_category": {
                    cat: _summary_json(s, ks) for cat, s in per_cat.items()
                },
                "turns": [_score_json(x, ks) for x in scores],
            }
            for name, (spec, scores, per_cat, overall) in results.items()
        },
    }


def write_product(product: dict, out_dir: str, stem: str) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{stem}.json"
    # sort_keys + 显式排序过的列表 → 产物逐字节可复现（阶段 8 的确定性靠这个）
    p.write_text(
        json.dumps(product, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return p


# ---------------------------------------------------------------------------
# 各模式的命令
# ---------------------------------------------------------------------------


def cmd_ledger(args: argparse.Namespace, cases: Sequence[Case]) -> int:
    ledger, targets = load_ledger(cases)
    st = ledger.stats
    print(
        f"\n[ledger] 用例 {len(cases)} 条 / {len(targets)} 轮；"
        f"可判轮 {sum(1 for t in targets if t.scored)}，"
        f"跳过 {sum(1 for t in targets if not t.scored)}"
        f"（其中负样本 {sum(1 for t in targets if t.expect_no_retrieval)}）"
    )
    print(
        f"[ledger] 片段均长 {sum(len(c.text) for c in ledger.chunks.values()) / max(1, st.chunks):.0f} 字符"
    )
    print("\n下一步：--mode replay --run run_dir/<id>   （先校准量具）")
    return 0


def cmd_replay(args: argparse.Namespace, cases: Sequence[Case]) -> int:
    if not args.run:
        print("--mode replay 需要 --run <录制目录>，例如：--run run_dir/c5c44bed")
        return 2

    allowed = {c.id for c in cases}
    bundle = load_replay_calls(args.run, allowed)
    total = len(bundle.calls) + bundle.skipped_deduped + bundle.skipped_failed + bundle.skipped_other

    print(f"[replay] run={bundle.run_id}  录制 cases_hash={bundle.run_cases_hash or '(无)'}")
    print(
        f"[replay] 工具调用 {total} 次 → 可重放 {len(bundle.calls)}"
        f"（检索 {bundle.n_retrieval} / 目录 {bundle.n_catalog}"
        f"{f' / BOSS {bundle.n_boss}' if bundle.n_boss else ''}）"
        f"  跳过：去重 {bundle.skipped_deduped} / 失败 {bundle.skipped_failed}"
        f" / 其他 {bundle.skipped_other}"
    )

    report = check_replay(
        bundle,
        ignore_chars=bool(getattr(args, "ignore_chars", False)),
        allow_more=bool(getattr(args, "allow_more", False)),
    )
    allow_more = bool(getattr(args, "allow_more", False))
    if allow_more:
        print(
            "[replay] --allow-more：判据是**有序前缀**（既有片段一个不丢、顺序不变），"
            "允许尾部多出片段；字符数不比（隐含 --ignore-chars）"
        )
    elif getattr(args, "ignore_chars", False):
        print("[replay] --ignore-chars：只比 id，不比字符数（有意改输出格式时用）")
    ok_ret = f"{report.matched_retrieval}/{report.checked_retrieval}"
    ok_cat = f"{report.matched_catalog}/{report.checked_catalog}"
    # 两个计数要各自给结论：否则目录类明明 30/30，也会跟着检索类的失败显示 ❌。
    ret_ok = report.matched_retrieval == report.checked_retrieval
    cat_ok = report.matched_catalog == report.checked_catalog
    ret_label = "既有片段全部保留（超集）" if allow_more else "检索类逐位一致"
    parts = [
        f"{ret_label} {ok_ret} {'✅' if ret_ok else '❌'}",
        f"目录类字符数一致 {ok_cat} {'✅' if cat_ok else '❌'}",
    ]
    if report.checked_boss:
        boss_ok = report.matched_boss == report.checked_boss
        parts.append(
            f"BOSS 类 {report.matched_boss}/{report.checked_boss} {'✅' if boss_ok else '❌'}"
        )
    print("[replay] " + "    ".join(parts))

    # 返回空片段的检索调用：不是错，是"按这些参数没找到"。
    # 基线里唯一的一条是模型编了个不存在的 doc_id（skill_kali，真实是 skill_khali）——
    # 把它打印出来，是"错误是观察，不是异常"这条纪律的现场证据。
    empties = [
        c for c in bundle.calls if c.kind == "retrieval" and not c.expect_chunk_ids
    ]
    if empties:
        print(f"[replay] 有 {len(empties)} 次检索返回空片段（不是错，是没找到）：")
        for c in empties[:5]:
            try:
                doc_id = str(json.loads(c.params).get("doc_id") or "")
            except json.JSONDecodeError:
                doc_id = ""
            hint = suggest_doc_ids(doc_id) if doc_id else []
            extra = f"  相近的真实 id：{hint}" if hint else ""
            print(f"  - {c.case_id}:t{c.turn_idx}  {c.tool}  doc_id={doc_id!r}{extra}")

    if report.mismatches:
        newly_hit = [
            m for m in report.mismatches
            if m.field == "chunk_ids" and not m.expected and m.actual
        ]
        if len(newly_hit) == len(report.mismatches):
            print(
                f"\n[replay] 不一致 {len(newly_hit)} 处，**全部是「原本空 → 现在命中」**。\n"
                "  这类差异通常不是回归：旧录制里的调用参数（如把片段头整串 `seren#2` 当 doc_id）\n"
                "  现在被容错解析了。判据：既有「原本有片段」的调用必须 0 变化（见 docs/handoff-w6 §6.2）。"
            )
        print(f"\n[replay] 不一致 {len(report.mismatches)} 处（只列前 10 条）：")
        for m in report.mismatches[:10]:
            print(f"  ✗ {m.case_id}:t{m.turn_idx}  {m.tool}  [{m.field}]")
            print(f"      params   = {m.params}")
            print(f"      expected = {m.expected!r}")
            print(f"      actual   = {m.actual!r}")
        if len(report.mismatches) > 10:
            print(f"  …… 其余 {len(report.mismatches) - 10} 处省略")
        print(
            "\n诊断顺序（别瞎猜）：\n"
            "  1) 知识库被改过 → 看 knowledge/ 的 mtime，或跑 --mode ledger 看 doc_chars 交叉校验\n"
            "  2) 分块参数变了 → settings.chunk_min_chars / chunk_max_chars\n"
            "  3) 打分变了（集合相同但顺序不同）→ tokenize / BM25 参数 / 多关键词合并顺序\n"
            "  4) 参数传反了 → 工具层是 (doc_id, retrieval_texts)，检索层是 (queries, doc_id)\n"
            "  5) 输出格式变了（chunk_ids 对但字符数不对）→ build_knowledge_block 的片段头"
        )

    product = {
        "bench_version": 1,
        "mode": "replay",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run": str(args.run),
        "run_id": bundle.run_id,
        "run_cases_hash": bundle.run_cases_hash,
        "counts": {
            "total": total,
            "replayable": len(bundle.calls),
            "retrieval": bundle.n_retrieval,
            "catalog": bundle.n_catalog,
            "boss": bundle.n_boss,
            "skipped_deduped": bundle.skipped_deduped,
            "skipped_failed": bundle.skipped_failed,
            "skipped_other": bundle.skipped_other,
        },
        "checked": report.checked,
        "matched": report.matched,
        "mismatches": [
            {
                "case_id": m.case_id,
                "turn_idx": m.turn_idx,
                "tool": m.tool,
                "field": m.field,
                "params": m.params,
                "expected": m.expected,
                "actual": m.actual,
            }
            for m in report.mismatches
        ],
    }
    path = write_product(product, args.out_dir, f"replay.{bundle.run_id}")
    print(f"\n[out] {path}")
    return 0 if report.ok else 1


def _doc_sequence(hits: Sequence[Hit]) -> tuple[list[str], dict[str, str]]:
    """把有序命中折成（文档顺序，每篇首个片段）。"""
    order: list[str] = []
    first: dict[str, str] = {}
    for h in hits:
        if h.doc_id not in first:
            first[h.doc_id] = h.chunk_id
            order.append(h.doc_id)
    return order, first


def cmd_parity(args: argparse.Namespace, cases: Sequence[Case]) -> int:
    """生产函数 vs bench 变体：比对"文档顺序 + 每篇首片段"。

    为什么不逐条比 chunk_id：`search_chunks` 按文档归并（每篇 1 段），
    `chunk_global*` 是纯 top-k 片段，两者形状不同；能对齐的只有**文档顺序**。
    篇内首片段的 tie-break（全局 `chunk_id` vs 篇内 `seq`）允许不同，单独计数通报。

    默认配对会跟着 backend 的配置走：
        A = backend_search（生产 `search_chunks`）
        B = chunk_global_heading_a<settings.heading_alpha>
    这样 W3-b 之后对照不会"自动失效"——变的是参考对象，不是校验本身。
    """
    ledger, targets = load_ledger(cases)
    try:
        items = [
            i
            for i in build_probe_items(args.input, targets, args.probe)
            if i.target.scored
        ]
    except (ValueError, FileNotFoundError) as e:
        print(f"[parity] 输入构造失败：{e}")
        return 2

    alpha = settings.heading_alpha
    a_name = args.retriever_a or "backend_search"
    b_name = args.retriever_b or f"chunk_global_heading_a{alpha:g}"
    specs = make_retrievers(
        ledger,
        chunk_min_score=CHUNK_MIN_SCORE,
        nav_docs=NAV_DOCS,
        heading_alphas=(alpha,),
    )
    missing = [n for n in (a_name, b_name) if n not in specs]
    if missing:
        print(f"[parity] 未知的检索器：{missing}（可用：{sorted(specs)}）")
        return 2
    a, b = specs[a_name], specs[b_name]

    same_tok = backend_tokenize("强化核心 HEXA") == _tokenize_uni_bi("强化核心 HEXA")
    print(f"[parity] A={a_name}  tokenizer={a.tokenizer}")
    print(f"[parity] B={b_name}  tokenizer={b.tokenizer}")
    print(f"[parity] backend 分词 == bench(uni+bi) 语义：{same_tok}")
    print(f"[parity] backend heading_alpha = {alpha}")
    if not same_tok:
        print(
            "[parity][WARN] backend 的分词与 bench 变体不同 —— "
            "差异可能来自分词，不是搬运错误"
        )

    kmax = len(ledger.chunks)
    checked = doc_bad = chunk_bad = 0
    details: list[tuple[str, int, list[str], list[str]]] = []
    for item in items:
        checked += 1
        oa, fa = _doc_sequence(a.fn(item.queries, kmax))
        ob, fb = _doc_sequence(b.fn(item.queries, kmax))
        if oa != ob:
            doc_bad += 1
            if len(details) < 5:
                details.append(
                    (item.target.case_id, item.target.turn_idx, oa[:6], ob[:6])
                )
        else:
            for d in ob:
                if fa.get(d) != fb.get(d):
                    chunk_bad += 1
                    break

    print(
        f"\n[parity] 请求 {checked} 条 | 文档顺序不一致 {doc_bad} | "
        f"每篇首片段不一致（tie-break 允许）{chunk_bad}"
    )
    if details:
        print("\n[parity] 前几处文档顺序差异：")
        for case_id, turn_idx, oa, ob in details:
            print(f"  ✗ {case_id}:t{turn_idx}")
            print(f"      A: {oa}")
            print(f"      B: {ob}")
        print(
            "\n诊断顺序（别瞎猜）：\n"
            "  1) backend 分词与 bench 变体是否一致（看上面的 same_tok）\n"
            "  2) backend heading_alpha 与 bench 的 α 是否一致\n"
            "  3) 两边的 tie-break 是否一致（全局 chunk_id vs 篇内 seq）\n"
            "  4) 知识库/分块参数是否漂移（先跑 --mode selfcheck 的 ledger_invariants）"
        )
    elif chunk_bad:
        print(
            "[parity] 文档顺序完全一致，只有首片段因同分 tie-break 不同 —— "
            "属预期，不算搬运错误"
        )
    return 0 if doc_bad == 0 else 1


def cmd_probe(args: argparse.Namespace, cases: Sequence[Case]) -> int:
    ledger, targets = load_ledger(cases)
    try:
        items = build_probe_items(args.input, targets, args.probe)
    except (ValueError, FileNotFoundError) as e:
        print(f"[probe] 输入构造失败：{e}")
        return 2
    skipped = sum(1 for i in items if not i.target.scored)
    print(f"[probe] 输入={args.input}  请求 {len(items)} 条（其中跳过 {skipped} 条负样本/无检索断言）")

    missing, required = probe_coverage(targets, items, args.input)
    if missing:
        head = "、".join(missing[:8]) + ("……" if len(missing) > 8 else "")
        print(
            f"[probe][WARN] 有 {len(missing)} 轮没有探针条目（本模式应覆盖 {required} 轮），"
            f"不会进分母：{head}\n"
            f"            探针文件={args.probe or '(未给)'}；补齐后再跑，否则这一轮等于没测"
        )
    else:
        print(f"[probe] 覆盖 {required}/{required} 轮 ✅")

    if args.input == "p3":
        for note in probe_hop_reachability(ledger, items):
            print(f"[probe][WARN] {note}")

    all_specs = make_retrievers(
        ledger,
        chunk_min_score=CHUNK_MIN_SCORE,
        nav_docs=NAV_DOCS,
        heading_alphas=tuple(args.heading_alpha or ()),
    )
    selected = _select_retrievers(all_specs, args.retriever)

    results: dict[
        str, tuple[RetrieverSpec, list[TurnScore], dict[str, Summary], Summary]
    ] = {}
    for name, spec in selected.items():
        if name == "rrf":
            print(f"\n[retriever] {name}  —— 未实现（W3-c 的插槽），跳过")
            continue
        scores, per_cat, overall = evaluate(ledger, spec, items, KS)
        results[name] = (spec, scores, per_cat, overall)
        render_retriever(name, spec, scores, per_cat, overall, KS)

    if not results:
        print("\n没有可跑的检索器。")
        return 2

    product = build_product(
        mode="probe",
        input_kind=args.input,
        cases=cases,
        ledger=ledger,
        results=results,
        ks=KS,
        params_extra={"heading_alphas": list(args.heading_alpha or [])},
    )
    stem = f"{cases_hash(cases)}.probe.{args.input}"
    path = write_product(product, args.out_dir, stem)
    print(f"\n[out] {path}")
    print("[out] 对比两次改动：--diff <旧>.json <新>.json")
    return 0


def _score_signature(spec: RetrieverSpec, items: Sequence, kmax: int) -> list:
    """一次检索的完整指纹（用于确定性检查）。"""
    sig = []
    for item in items:
        hits = spec.fn(item.queries, kmax)
        sig.append(tuple((h.chunk_id or h.doc_id, round(h.score, 9)) for h in hits))
    return sig


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) < 1e-9


def selfcheck_roundtrip(run_path: str, ledger: ChunkLedger) -> tuple[str, str]:
    """把录制里的 injected_chunk_ids 喂给 judge_turn，与 eval.metrics.judge 逐轮比。"""
    from eval.metrics import judge as metrics_judge

    run = load_run(run_path)
    checked = 0
    diffs: list[str] = []
    for case_rec in run.cases:
        snap = case_rec.case
        for rec in case_rec.turns:
            turns = snap.get("turns") or []
            if rec.turn_idx >= len(turns) or not isinstance(turns[rec.turn_idx], dict):
                return (
                    "SKIP",
                    f"{snap.get('id')} 的用例快照早于 expect_per_turn 改造，无法按轮判定",
                )
            target = target_from_snapshot(snap, rec.turn_idx)
            if not target.scored:
                continue
            hits = [
                Hit(doc_id=cid.split("#")[0], chunk_id=cid)
                for cid in rec.injected_chunk_ids
            ]
            k = max(1, len(hits))
            try:
                score = judge_turn(ledger, target, hits, (k,))
            except NotImplementedError as e:
                return "SKIP", f"judge_turn 尚未实现（阶段 5）：{e}"
            verdict = metrics_judge(snap, rec)
            checked += 1
            if not _close(score.doc_recall.get(k), verdict.doc_recall) or not _close(
                score.anchor_hit.get(k), verdict.ctx_recall
            ):
                diffs.append(
                    f"{target.case_id}:t{target.turn_idx} "
                    f"doc {verdict.doc_recall} vs {score.doc_recall.get(k)}  "
                    f"ctx {verdict.ctx_recall} vs {score.anchor_hit.get(k)}"
                )
    if diffs:
        head = "；".join(diffs[:5])
        return "FAIL", f"{len(diffs)}/{checked} 轮口径不一致（前 5 条：{head}）"
    return "PASS", f"{checked} 轮与 eval.metrics.judge 逐位相等"


def cmd_selfcheck(args: argparse.Namespace, cases: Sequence[Case]) -> int:
    ledger, targets = load_ledger(cases)
    all_specs = make_retrievers(
        ledger, chunk_min_score=CHUNK_MIN_SCORE, nav_docs=NAV_DOCS
    )
    rows: list[tuple[str, str, str]] = []

    st = ledger.stats
    rows.append(
        (
            "ledger_invariants",
            "PASS",
            f"docs={st.docs} chunks={st.chunks} anchors_ok={st.anchors_ok} "
            f"straddle={st.anchors_straddle} unreachable={st.anchors_unreachable}",
        )
    )

    if args.run:
        bundle = load_replay_calls(args.run, {c.id for c in cases})
        allow_more = bool(getattr(args, "allow_more", False))
        report = check_replay(bundle, allow_more=allow_more)
        detail = (
            f"检索 {report.matched_retrieval}/{report.checked_retrieval}"
            f"{'（超集口径）' if allow_more else ''}，"
            f"目录 {report.matched_catalog}/{report.checked_catalog}，"
            f"跳过去重 {bundle.skipped_deduped}"
        )
        # "原本空、现在有片段"不是回归：这是 `resolve_doc_id` 容错修复的**预期效果**
        # （旧录制里模型把 `seren#2` 整串当 doc_id 传，现在能解析成 `seren`）。
        # 把这种差异单独说清楚，否则自检只会留下一个红叉，下一个人得从头查一遍。
        newly_hit = [
            m for m in report.mismatches
            if m.field == "chunk_ids" and not m.expected and m.actual
        ]
        others = [m for m in report.mismatches if m not in newly_hit]
        if newly_hit and not others:
            rows.append(
                ("replay", "PASS*",
                 f"{detail}；{len(newly_hit)} 处「原本空→现在命中」= resolve_doc_id 容错修复的预期效果"
                 "（旧录制早于该修复；以新录制为准）")
            )
        else:
            rows.append(("replay", "PASS" if report.ok else "FAIL",
                         f"{detail}，不一致 {len(others)} 处"
                         + ("" if report.ok else "（若本轮做了 C1/C3 这类「只增不减」的改动，用 --allow-more 复核）")))

        # B3 自证：超集模式只放宽"尾部多出片段"，不能放过"丢片段/改顺序"
        am_ok, am_detail = selfcheck_allow_more(bundle)
        rows.append(("allow_more", "PASS" if am_ok else "FAIL", am_detail))
    else:
        rows.append(("replay", "SKIP", "未给 --run"))

    items_p1 = build_probe_items("p1", targets)
    kmax = max(KS)
    det_names = [
        n
        for n in ("doc_level", "chunk_global", "chunk_global_bi", "two_stage_nav")
        if n in all_specs
    ]
    det_ok, det_detail = True, []
    for name in det_names:
        spec = all_specs[name]
        sig1 = _score_signature(spec, items_p1, kmax)
        sig2 = _score_signature(spec, items_p1, kmax)
        if sig1 != sig2:
            det_ok = False
            det_detail.append(name)
    rows.append(
        (
            "determinism",
            "PASS" if det_ok else "FAIL",
            f"{len(det_names)} 个检索器 × {len(items_p1)} 条请求，两遍结果一致"
            if det_ok
            else f"不一致：{det_detail}（多半是遍历了 set/dict 丢了排序）",
        )
    )

    hop_notes, hop_ok = [], True
    for case_id, hop_doc, keyword in KNOWN_FAILURE_HOPS:
        target = next((t for t in targets if t.case_id == case_id), None)
        if target is None:
            hop_notes.append(f"{case_id}: 未选中")
            continue
        whole = all_specs["chunk_global"].fn([target.query], 5)
        whole_rank = next(
            (i for i, h in enumerate(whole, 1) if h.doc_id == hop_doc), None
        )
        named = all_specs["chunk_global"].fn([keyword], 5)
        named_rank = next(
            (i for i, h in enumerate(named, 1) if h.doc_id == hop_doc), None
        )
        hop_notes.append(
            f"{case_id}: 整句 rank={whole_rank or 'miss'}"
            f" / {keyword!r} rank={named_rank or 'miss'}"
        )
        if named_rank != 1:
            hop_ok = False
    rows.append(
        (
            "known_failures",
            "PASS" if hop_ok else "FAIL",
            "；".join(hop_notes) or "未选中相关用例",
        )
    )

    if args.run:
        try:
            status, detail = selfcheck_roundtrip(args.run, ledger)
        except NotImplementedError as e:  # 防御：万一 judge 里又抛出来
            status, detail = "SKIP", f"judge_turn 尚未实现：{e}"
        rows.append(("roundtrip", status, detail))
    else:
        rows.append(("roundtrip", "SKIP", "未给 --run"))

    print("\n[selfcheck]")
    for name, status, detail in rows:
        print(f"  {name:<18}{status:<6}{detail}")

    failed = [r for r in rows if r[1] == "FAIL"]
    if failed:
        print(f"\n[selfcheck] FAIL {len(failed)} 项：" + ", ".join(r[0] for r in failed))
        return 1
    skipped = [r for r in rows if r[1] == "SKIP"]
    print(
        f"\n[selfcheck] 通过（{len(rows) - len(skipped)} 项 PASS"
        + (f"，{len(skipped)} 项 SKIP：{', '.join(r[0] for r in skipped)}" if skipped else "")
        + "）"
    )
    if any(r[0] == "roundtrip" and r[1] == "SKIP" and "judge_turn" in r[2] for r in rows):
        print(
            "  下一步：在 eval/bench_core.py 实现 judge_turn（docstring 里有 6 条口径），"
            "再跑一次这条命令，roundtrip 会转成 PASS。"
        )
    return 0


def cmd_show(args: argparse.Namespace, cases: Sequence[Case]) -> int:
    ledger, targets = load_ledger(cases)
    all_specs = make_retrievers(
        ledger, chunk_min_score=CHUNK_MIN_SCORE, nav_docs=NAV_DOCS
    )
    picked = [t for t in targets if t.case_id == args.show_scores]
    if not picked:
        close = difflib.get_close_matches(
            args.show_scores, sorted({t.case_id for t in targets}), n=3
        )
        print(f"找不到用例 {args.show_scores!r}。" + (f"相近的：{close}" if close else ""))
        return 2

    for t in picked:
        print(f"\n=== {t.case_id} turn {t.turn_idx} ===")
        print(f"query: {t.query}")
        print(f"expect_docs: {list(t.expect_docs)}   anchors: {list(t.anchors)}")
        for name, spec in all_specs.items():
            if name == "rrf":
                continue
            hits = spec.fn([t.query], args.top_n)
            print(f"\n-- {name} ({spec.granularity}) top {len(hits)} --")
            for i, h in enumerate(hits, 1):
                ci = ledger.chunks.get(h.chunk_id)
                mark = "*" if h.doc_id in t.expect_docs else " "
                label = h.chunk_id if h.chunk_id else f"(doc) {h.doc_id}"
                heading = (ci.heading_path if ci else "")[:36]
                preview = (ci.text[:46].replace("\n", " ") if ci else "")
                print(
                    f" {mark}{i:>2}. {label:<26}{h.score:>9.3f}  {heading:<38}{preview}"
                )
    return 0


def cmd_diff(a_path: str, b_path: str, ks: Sequence[int]) -> int:
    def _read(p: str) -> dict:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        a, b = _read(a_path), _read(b_path)
    except FileNotFoundError as e:
        print(f"读不到产物：{e}")
        return 2
    if "retrievers" not in a or "retrievers" not in b:
        print("这两份产物里没有 retrievers（可能是 replay 产物）—— --diff 只比 probe 产物。")
        return 2

    ha = (a.get("meta") or {}).get("cases_hash")
    hb = (b.get("meta") or {}).get("cases_hash")
    print(f"A: {a_path}  cases_hash={ha}  input={a.get('input')}")
    print(f"B: {b_path}  cases_hash={hb}  input={b.get('input')}")
    if ha != hb:
        print("[WARN] cases_hash 不同：用例集变了，逐轮数字不可直接对比（只作参考）")
    if a.get("input") != b.get("input"):
        print("[WARN] 输入路径不同（p1 vs p3 等）：这比较的是两件事")

    metrics: list[tuple[str, str]] = []
    for k in ks:
        metrics.append((f"R@{k}", f"doc_recall"))
    metrics.append(("MRR", "mrr"))
    for k in ANCHOR_KS:
        if k in ks:
            metrics.append((f"A@{k}", "anchor_hit"))

    shared = sorted(set(a["retrievers"]) & set(b["retrievers"]))
    if not shared:
        print("两份产物没有共同的检索器。")
        return 2

    for name in shared:
        ra, rb = a["retrievers"][name], b["retrievers"][name]
        print(f"\n[{name}]")
        print(f"{'category':<16}{'metric':<8}{'A':>8}{'B':>8}{'Δ':>9}")
        print("-" * 49)
        cats = ["OVERALL"] + sorted(
            set(ra.get("by_category") or {}) | set(rb.get("by_category") or {})
        )
        for cat in cats:
            if cat == "OVERALL":
                sa, sb = ra.get("overall") or {}, rb.get("overall") or {}
            else:
                sa = (ra.get("by_category") or {}).get(cat) or {}
                sb = (rb.get("by_category") or {}).get(cat) or {}
            for label, field in metrics:
                key = label[2:] if "@" in label else None
                if field == "doc_recall":
                    va = (sa.get("doc_recall") or {}).get(key)
                    vb = (sb.get("doc_recall") or {}).get(key)
                elif field == "anchor_hit":
                    va = (sa.get("anchor_hit") or {}).get(key)
                    vb = (sb.get("anchor_hit") or {}).get(key)
                else:
                    va, vb = sa.get("mrr"), sb.get("mrr")
                if va is None and vb is None:
                    continue
                delta = (
                    f"{(vb - va):+.2f}" if va is not None and vb is not None else "--"
                )
                print(
                    f"{cat:<16}{label:<8}{_fmt(va):>8}{_fmt(vb):>8}{delta:>9}"
                )
    return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    # 控制台编码兜底：报告里有中文，重定向到文件时 Windows 默认可能是 GBK。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - 改不了就算了，不该影响测量
        pass

    args = _arg_parser().parse_args(argv)
    if args.diff:
        return cmd_diff(args.diff[0], args.diff[1], KS)

    try:
        cases = prepare_cases(args)
        if args.show_scores:
            return cmd_show(args, cases)
        if args.mode == "ledger":
            return cmd_ledger(args, cases)
        if args.mode == "replay":
            return cmd_replay(args, cases)
        if args.mode == "selfcheck":
            return cmd_selfcheck(args, cases)
        if args.mode == "parity":
            return cmd_parity(args, cases)
        return cmd_probe(args, cases)
    except NotImplementedError as e:
        # 骨架已就绪、判定还没写：给一句人话，而不是一整页 traceback。
        print(f"\n[未实现] {e}")
        print(
            "  位置：eval/bench_core.py 的 judge_turn（docstring 里有 6 条口径）。\n"
            "  其余阶段（回放、检索器、聚合、报告、自检）都已可用。"
        )
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
