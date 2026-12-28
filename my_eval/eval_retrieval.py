import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import statistics
import time
from backend.config import settings

from backend.knowledge.chunker import KnowledgeChunk
from backend.observability.trace import KIND_TOOL, TurnTrace, bind_trace, span_timer
from my_eval.eval import EvalCase
from backend.knowledge import retrieval


@dataclass(frozen=True)
class RetrievalResult:
    id: str  # case_id
    first_hit_rank: int | None  # 首次命中排名
    hit_at_5: bool | None  # 是否top5命中
    hit_at_10: bool | None  # 是否top10命中
    rr: float | None  # 倒数排名，命中时1/first_hit_rank，未命中时0.0
    span_durations: dict[str, float] | None  # 各分路耗时
    total_ms: float | None  # 总耗时
    top1_chunk_id: str | None  # rank1的chunk


@dataclass(frozen=True)
class RetrievalStatics:
    name: str  # 模式名称
    hit_at_5: float = 0.0  # hit@5平均
    hit_at_10: float = 0.0  # hit@10平均
    mrr: float = 0.0  # 倒数排名
    avg_ms: float = 0.0  # 平均耗时
    p50_ms: float = 0.0  # 耗时中位数
    span_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    mode: str
    glossary_enabled: bool
    rerank_enable: bool


@contextmanager
def override_settings(cfg: RetrievalConfig):
    old = (settings.retrieval_mode, settings.glossary_enabled, settings.rerank_enable)
    settings.retrieval_mode = cfg.mode
    settings.glossary_enabled = cfg.glossary_enabled
    settings.rerank_enable = cfg.rerank_enable
    try:
        yield
    finally:
        settings.retrieval_mode, settings.glossary_enabled, settings.rerank_enable = old


CONFIGS = [
    RetrievalConfig("BM25", "bm25", False, False),
    RetrievalConfig("Vector", "vector", False, False),
    RetrievalConfig("Hybrid + Glossary", "hybrid", True, False),
    RetrievalConfig("Hybrid + Glossary + Rerank", "hybrid", True, True),
]


def run_eval_retrieval(case: EvalCase, cfg: RetrievalConfig) -> RetrievalResult:
    query = case.question

    def is_chunk_hit(chunk: KnowledgeChunk):
        if case.expected_chunk_ids:
            return chunk.chunk_id in case.expected_chunk_ids

        if case.expected_doc_ids and chunk.doc_id not in case.expected_doc_ids:
            return False

        chunk_text = chunk.text.lower()
        all_ok = all(k.lower() in chunk_text for k in case.must_contain_all)
        any_ok = not case.must_contain_any or any(
            k.lower() in chunk_text for k in case.must_contain_any
        )
        return all_ok and any_ok

    trace = TurnTrace(
        request_id=f"eval-case:{case.id}",
        conversation_id=f"eval-conversation:{case.id}",
    )

    with bind_trace(trace):
        parent_span = trace.start_span(
            name="tool_call:search_knowledge", kind=KIND_TOOL, step=1
        )
        with span_timer(parent_span):
            retrieval_result = retrieval._rank_chunks_hybrid(queries=[query])
        chunks = [retrieval._CHUNKS[r[0]] for r in retrieval_result[:10]]

        first_hit_rank, _ = next(
            (
                (idx, chunk)
                for idx, chunk in enumerate(chunks, start=1)
                if is_chunk_hit(chunk)
            ),
            (None, None),
        )

        hit_at_5 = first_hit_rank is not None and first_hit_rank <= 5
        hit_at_10 = first_hit_rank is not None
        rr = 1.0 / first_hit_rank if first_hit_rank is not None else 0.0

        span_durations: dict[str, float] = {}
        for span in trace.spans:
            if not span.name.startswith("retrieval:"):
                continue
            _, retrieval_stage = span.name.split(":")
            span_durations[retrieval_stage] = span.duration_ms

        if cfg.mode == "bm25":
            span_durations["vector"] = 0.0
            span_durations["rrf"] = 0.0
        if cfg.mode == "vector":
            span_durations["bm25"] = 0.0
            span_durations["rrf"] = 0.0
        if not cfg.rerank_enable:
            span_durations["rerank"] = 0.0

        top1_chunk_id = (
            retrieval_result[0][0]
            if retrieval_result and len(retrieval_result) > 0
            else None
        )

        return RetrievalResult(
            id=case.id,
            first_hit_rank=(
                first_hit_rank
                if first_hit_rank is not None and first_hit_rank <= 10
                else None
            ),
            hit_at_5=hit_at_5,
            hit_at_10=hit_at_10,
            rr=rr,
            span_durations=span_durations,
            total_ms=parent_span.duration_ms,
            top1_chunk_id=top1_chunk_id,
        )


def run_ablation_for_config(
    cases: list[EvalCase], cfg: RetrievalConfig
) -> tuple[RetrievalStatics, list[RetrievalStatics]]:
    with override_settings(cfg):
        retrieval_results: list[RetrievalResult] = [
            run_eval_retrieval(c, cfg) for c in cases
        ]

        case_count = len(cases)
        hit_at_5 = sum([1 if r.hit_at_5 else 0 for r in retrieval_results]) / case_count
        hit_at_10 = (
            sum([1 if r.hit_at_10 else 0 for r in retrieval_results]) / case_count
        )
        mrr = round(sum([r.rr for r in retrieval_results]) / case_count, 3)
        durations = [r.total_ms for r in retrieval_results]
        avg_ms = sum(durations) / case_count
        p50_ms = statistics.median(durations)
        span_durations: dict[str, float] = {}
        for stage in ["bm25", "vector", "rrf", "rerank"]:
            durations = [r.span_durations.get(stage, 0.0) for r in retrieval_results]
            avg_duration = sum(durations) / case_count
            span_durations[stage] = avg_duration

        return (
            RetrievalStatics(
                name=cfg.name,
                hit_at_5=hit_at_5,
                hit_at_10=hit_at_10,
                mrr=mrr,
                avg_ms=avg_ms,
                p50_ms=p50_ms,
                span_ms=span_durations,
            ),
            retrieval_results,
        )


eval_set: list[EvalCase] = [
    # --- 1. 玩家黑话 / 别名类（4 题）---
    EvalCase(
        id="slang-kalos-laser",
        category="slang",
        question="打狗P2的嘴炮怎么躲？能用主教门挡吗？",
        expected_doc_ids=["kalos"],
        must_contain_any=["激光吐息", "Laser Breath"],
    ),
    EvalCase(
        id="slang-kalos-jump",
        category="slang",
        question="打狗的大跳机制怎么判定，怎么躲？",
        expected_doc_ids=["kalos"],
        must_contain_any=["亚空间潜入", "Subspace Infiltration"],
    ),
    EvalCase(
        id="slang-bm-jail",
        category="slang",
        question="老黑P2激光牢笼怎么找安全点？",
        expected_doc_ids=["black-mage"],
        must_contain_any=["激光牢笼", "Laser Jail"],
    ),
    EvalCase(
        id="slang-il-bolt",
        category="slang",
        question="冰雷落雷技能的效果和冷却是多少？",
        expected_doc_ids=["skill_arch-mage-ice-lightning-"],
        must_contain_all=["Bolt Barrage"],
    ),
    # --- 2. 中英跨语言技能查询类（3 题：纯中文查英文正文）---
    EvalCase(
        id="xlang-bishop-revive",
        category="cross_lingual",
        question="主教复活倒地队友后给多少秒无敌？冷却时间是多少？",
        expected_doc_ids=["skill_bishop"],
        must_contain_all=["Resurrection"],
    ),
    EvalCase(
        id="xlang-paladin-iframe",
        category="cross_lingual",
        question="圣骑士提前主动结束无敌技能时，冷却时间会怎么缩短？",
        expected_doc_ids=["skill_paladin"],
        must_contain_all=["Sacrosanctity"],
    ),
    EvalCase(
        id="xlang-shadower-smoke",
        category="cross_lingual",
        question="刀飞的烟雾弹在范围内能加多少暴击伤害、减免多少比例HP伤害？",
        expected_doc_ids=["skill_shadower"],
        must_contain_all=["Smokescreen"],
    ),
    # --- 3. 精确英文术语 / 专名类（2 题：检验 BM25 精确匹配保底）---
    EvalCase(
        id="exact-flame-abyssal",
        category="exact_term",
        question="Abyssal Rebirth Flame 可以洗出哪几个档位的附加选项？",
        expected_doc_ids=["flame-additional-options"],
        must_contain_all=["Abyssal"],
    ),
    EvalCase(
        id="exact-sonic-blow",
        category="exact_term",
        question="Sonic Blow 施放期间按住按键减伤多少？怎么提前取消？",
        expected_doc_ids=["skill_shadower"],
        must_contain_all=["Sonic Blow"],
    ),
    # --- 4. 高频词多噪声类（1 题：全库 40+ 文档都有 Erda Nova，放大 Reranker 排噪收益）---
    EvalCase(
        id="noise-bm-bind",
        category="noise_rerank",
        question="哪些绑定技能对老黑有效，Erda Nova 和 Zero 临界绑定能绑住吗？",
        expected_doc_ids=["black-mage"],
        must_contain_all=["Erda Nova", "Origin"],
    ),
]


def main():

    # 启动预热
    retrieval._ensure_indexes()
    with override_settings(CONFIGS[-1]):
        run_ablation_for_config(cases=eval_set[:1], cfg=CONFIGS[-1])

    results: tuple[RetrievalStatics, list[RetrievalResult]] = []
    for cfg in CONFIGS:
        statics, l = run_ablation_for_config(cases=eval_set, cfg=cfg)
        results.append((statics, l))

    lines = [
        f"# 汇总统计",
        "| ID | hit@5 | hit@10 | mrr@10 | 耗时平均数 | 耗时中位数 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, _ in results:
        line = [
            s.name,
            f"{s.hit_at_5:.1%}",
            f"{s.hit_at_10:.1%}",
            f"{s.mrr:.3f}",
            f"{s.avg_ms:.1f}",
            f"{s.p50_ms:.1f}",
        ]
        for stage in ["bm25", "vector", "rrf", "rerank"]:
            line.append(f"{s.span_ms.get(stage, 0.0):.1f}")

        lines.append("| " + " | ".join(line) + " |")

    for s, l in results:
        lines.append("---")
        name = s.name
        lines.extend(
            [
                f"# {name}",
                "| case_id | 首次命中排名 | hit@5 | hit@10 | rr | top1 chunk | 总耗时 | bm25耗时 | vector耗时 | rrf耗时 | rerank耗时 |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )

        for retrieval_result in l:
            line = [
                retrieval_result.id,
                f"{retrieval_result.first_hit_rank}",
                "YES" if retrieval_result.hit_at_5 else "NO",
                "YES" if retrieval_result.hit_at_10 else "NO",
                f"{retrieval_result.rr:.3f}",
                retrieval_result.top1_chunk_id,
                f"{retrieval_result.total_ms:.1f}",
            ]
            for stage in ["bm25", "vector", "rrf", "rerank"]:
                line.append(f"{retrieval_result.span_durations.get(stage, 0.0):.1f}")

            lines.append("| " + " | ".join(line) + " |")
    md = "\n".join(lines)
    print(md)
    out_path = Path(f"my_eval/eval_result/retrieval_result_{time.strftime("%Y-%m-%d_%H%M%S")}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
