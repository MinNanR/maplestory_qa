import asyncio
from dataclasses import dataclass
import dataclasses
from pathlib import Path
import time

from backend.agent.events import (
    ErrorPayload,
    FinalPayload,
    StagePayload,
    TokenPayload,
    UsagePayload,
)
from backend.agent.orchestrator import Orchestrator
from backend.conversation.manager import ConversationManager
from backend.llm.client import LLMClient
from backend.config import settings
from backend.observability.trace import KIND_LLM, KIND_TOOL
from my_eval.eval_cache import EvalCacheTurnResult

SCENARIOS: dict[str, list[str]] = {
    "theme-drift": [
        "卡洛斯 P1 和 P2 有哪些核心机制？",
        "火毒法师玩家对各个致命机制可以怎么应对？",
        "次元神隐CD60秒，留给哪个秒杀机制比较合适？",
        "这个技能1级和满级有什么不同？点1级用来应对卡洛斯的秒杀可以吗？",
        "那它在塞伦里好用吗？可以用挡什么技能？",
        "塞伦和卡洛斯哪个更难？",
        "卡洛斯的困难和极限模式输出要求差多少？"
    ],
    "fold_keep_recent_groups": [
        "火毒法师输出的核心技能有哪些?",
        "困难卡洛斯有多少血？",
        "困难卡洛斯有什么奖励？",
        "火毒的有哪些技能可以挡困难卡洛斯的各个秒杀技能？",
        "那其他机制要怎么应对？"
    ]
}


async def run_scenario(
    id: str, query_list: list[str], orchestrator: Orchestrator
) -> list[EvalCacheTurnResult]:
    results: list[EvalCacheTurnResult] = []

    conversation_id = f"eval-cache-{id}"
    for turn_no, query in enumerate(query_list, start=1):
        turn_start = time.perf_counter()
        user_ttf_ms = None
        usage_payload = None
        error_message = None
        answer = ""
        try:
            async for event in orchestrator.run(
                conversation_id=conversation_id, message=query
            ):
                seg = event.payload
                if user_ttf_ms is None and isinstance(seg, TokenPayload):
                    if seg.text:
                        # 用户首字延迟
                        user_ttf_ms = (time.perf_counter() - turn_start) * 1000

                if isinstance(seg, UsagePayload):
                    usage_payload = seg

                if isinstance(seg, ErrorPayload):
                    error_message = seg.message

                if isinstance(seg, FinalPayload):
                    answer = seg.text

        except Exception as e:
            error_result = EvalCacheTurnResult(
                scenario_name=id,
                turn_no=turn_no,
                question=query,
                error=str(e),
            )
            results.append(error_result)
            break

        e2e_ms = (time.perf_counter() - turn_start) * 1000

        result = EvalCacheTurnResult(
            scenario_name=id,
            turn_no=turn_no,
            question=query,
            answer=answer,
            usage_payload=usage_payload,
            e2e_ms=e2e_ms,
            user_ttft_ms=user_ttf_ms,
            error=error_message,
        )
        results.append(result)

    return results


def _delta_pct(base: float, new: float) -> str:
    if not base:
        return "N/A"
    return f"{(new - base) / base:+.1%}"


def extract_tokens(l: list[EvalCacheTurnResult]) -> tuple[int, int, int, int]:
    """依次返回总input，未缓存input，缓存input，output"""
    llm_spans = [
        span
        for turn in l
        for span in turn.usage_payload.spans
        if span.get("kind") == KIND_LLM
    ]
    _input = sum(span.get("input_tokens") or 0 for span in llm_spans)
    _cached = sum(span.get("cached_tokens") or 0 for span in llm_spans)
    _output = sum(span.get("output_tokens") or 0 for span in llm_spans)
    return _input, _input - _cached, _cached, _output


def write_scenario(
    id: str,
    not_fold_results: list[EvalCacheTurnResult],
    fold_results: list[EvalCacheTurnResult],
) -> list[str]:
    uncached_input_price = settings.llm_price_input_per_mtok or 2
    cached_input_price = settings.llm_price_cached_per_mtok or 0.04
    output_price = settings.llm_price_output_per_mtok or 8
    model = settings.llm_model

    def _cost(_in, _cached, _out):
        return (
            (_in - _cached) * uncached_input_price
            + _cached * cached_input_price
            + _out * output_price
        ) / 1_000_000

    not_fold_input, not_fold_uncached, not_fold_cached, not_fold_output = (
        extract_tokens(not_fold_results)
    )
    not_fold_cost = _cost(not_fold_input, not_fold_cached, not_fold_output)
    not_fold_llm_count = sum(turn.usage_payload.llm_calls for turn in not_fold_results)
    not_fold_tool_call_count = sum(
        span.get("kind") == KIND_TOOL
        for turn in not_fold_results
        for span in turn.usage_payload.spans
    )
    not_fold_hit_rate = not_fold_cached / not_fold_input if not_fold_input > 0 else 0.0

    fold_input, fold_uncached, fold_cached, fold_output = extract_tokens(fold_results)
    fold_cost = _cost(fold_input, fold_cached, fold_output)
    fold_llm_count = sum(turn.usage_payload.llm_calls for turn in fold_results)
    fold_tool_call_count = sum(
        span.get("kind") == KIND_TOOL
        for turn in fold_results
        for span in turn.usage_payload.spans
    )
    fold_hit_rate = fold_cached / fold_input if fold_input > 0 else 0.0

    lines = [
        f"# 场景{id}",
        f"- 模型： {model} | 单价(CNY/1M):input={uncached_input_price:.2f} / cached={cached_input_price:.2f} / output={output_price:.2f}",
        "## Not Fold VS Fold 汇总对比",
        f"| Indicator| Not Fold | Fold | $Δ$ |",
        "|---|---|---|---|",
        f"|LLM Count|{not_fold_llm_count}|{fold_llm_count}|{_delta_pct(not_fold_llm_count, fold_llm_count)}|",
        f"|Tool Call Count|{not_fold_tool_call_count}|{fold_tool_call_count}|{_delta_pct(not_fold_tool_call_count, fold_tool_call_count)}|",
        f"|Input|{not_fold_input:,}|{fold_input:,}|{_delta_pct(not_fold_input, fold_input)}|",
        f"|Uncached Input|{not_fold_uncached:,}|{fold_uncached:,}|{_delta_pct(not_fold_uncached, fold_uncached)}|",
        f"|Cached Input|{not_fold_cached:,}|{fold_cached:,}|{_delta_pct(not_fold_cached, fold_cached)}|",
        f"|Hit Rate%|{not_fold_hit_rate:.1%}|{fold_hit_rate:.1%}|{_delta_pct(not_fold_hit_rate, fold_hit_rate)}|",
        f"|Cost(CNY)|{not_fold_cost:.4f}|{fold_cost:.4f}|{_delta_pct(not_fold_cost, fold_cost)}|",
        "---",
        f"## 逐轮对比(Not Fold -> Fold(Δ))",
    ]

    labels = [
        "轮次",
        "Total Input",
        "Uncached Input",
        "Cached Input",
        "Hit Rate(%)",
        "Cost(CNY)",
        "e2e(ms)",
        "Tool Call Count",
    ]
    lines.append("|" + " | ".join(labels) + "|")
    lines.append("|---" * len(labels) + "|")

    for turn_no, (not_fold_turn, fold_turn) in enumerate(
        zip(not_fold_results, fold_results), start=1
    ):
        _not_fold_input, _not_fold_uncached, _not_fold_cached, _not_fold_output = (
            extract_tokens([not_fold_turn])
        )
        _not_fold_cost = _cost(_not_fold_input, _not_fold_cached, _not_fold_output)
        _not_fold_tool_call_count = sum(
            span.get("kind") == KIND_TOOL
            for span in not_fold_turn.usage_payload.spans
        )
        _not_fold_hit_rate = (
            _not_fold_cached / _not_fold_input if _not_fold_input > 0 else 0.0
        )

        _fold_input, _fold_uncached, _fold_cached, _fold_output = extract_tokens(
            [fold_turn]
        )
        _fold_cost = _cost(_fold_input, _fold_cached, _fold_output)
        _fold_tool_call_count = sum(
            span.get("kind") == KIND_TOOL for span in fold_turn.usage_payload.spans
        )
        _fold_hit_rate = _fold_cached / _fold_input if _fold_input > 0 else 0.0

        line = [
            str(turn_no),
            f"{_not_fold_input:,} -> {_fold_input:,}({_delta_pct(_not_fold_input, _fold_input)})",
            f"{_not_fold_uncached:,} -> {_fold_uncached:,}({_delta_pct(_not_fold_uncached, _fold_uncached)})",
            f"{_not_fold_cached:,} -> {_fold_cached:,}({_delta_pct(_not_fold_cached, _fold_cached)})",
            f"{_not_fold_hit_rate:.1%} -> {_fold_hit_rate:.1%}({_delta_pct(_not_fold_hit_rate, _fold_hit_rate)})",
            f"{_not_fold_cost:.4f} -> {_fold_cost:.4f}({_delta_pct(_not_fold_cost, _fold_cost)})",
            f"{not_fold_turn.e2e_ms:.2f} -> {fold_turn.e2e_ms:.2f}({_delta_pct(not_fold_turn.e2e_ms, fold_turn.e2e_ms)})",
            f"{_not_fold_tool_call_count} -> {_fold_tool_call_count}({_delta_pct(_not_fold_tool_call_count, _fold_tool_call_count)})",
        ]
        lines.append("|" + " | ".join(line) + "|")

    lines.append("## 逐轮回答对比")
    for turn_no, (not_fold_turn, fold_turn) in enumerate(
        zip(not_fold_results, fold_results), start=1
    ):
        lines.append(f"### Turn {turn_no}: {not_fold_turn.question}")
        lines.append(f"**Not Fold**:\n{not_fold_turn.answer}\n")
        lines.append(f"**Fold**:\n{fold_turn.answer}\n")

    return lines


async def main():
    sem = asyncio.Semaphore(3)

    llm_client = LLMClient()

    async def work(id, query_list, folding_enable: bool):
        conversation_manager = ConversationManager()
        conversation_manager.policy = dataclasses.replace(
            conversation_manager.policy, fold_old_tool_messages=folding_enable
        )
        orchestrator = Orchestrator(
            llm_client=llm_client,
            conversation_manager=conversation_manager,
            trace_dir=f".eval_traces/p2/{'fold' if folding_enable else 'not_fold'}",
        )
        async with sem:
            scenario_results = await run_scenario(
                id=id, query_list=query_list, orchestrator=orchestrator
            )
            return id, scenario_results

    not_fold_eval_tasks = [
        work(id, query_list, False) for id, query_list in SCENARIOS.items()
    ]
    not_fold_results = dict(await asyncio.gather(*not_fold_eval_tasks))

    fold_eval_tasks = [
        work(id, query_list, True) for id, query_list in SCENARIOS.items()
    ]
    fold_results = dict(await asyncio.gather(*fold_eval_tasks))

    out_path = Path(
        f"my_eval/eval_result/folding_result_{time.strftime("%Y-%m-%d_%H%M%S")}.md"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md_list = []
    for id in SCENARIOS:
        if id not in not_fold_results or id not in fold_results:
            continue
        lines = write_scenario(id, not_fold_results[id], fold_results[id])
        md = "\n".join(lines)
        md_list.append(md)
        md_list.append("---")

    out_path.write_text("\n\n---\n\n".join(md_list), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
