import asyncio
from dataclasses import dataclass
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


@dataclass(frozen=True)
class EvalCacheTurnResult:
    scenario_name: str  # 场景名称
    turn_no: int  # 第几轮
    question: str  # 输入的问题
    usage_payload: UsagePayload | None = None  # 输出用量信息
    e2e_ms: float | None = None  # 延迟
    user_ttft_ms: float | None = None  # 用户首字延迟
    error: str | None = None
    answer: str | None = None  # 本轮最终回复


SCENARIOS: dict[str, list[str]] = {
    "kalos-multi-turn": [
        "卡洛斯 P1 和 P2 有哪些核心机制？",
        "刚才说的守护者狂暴怎么躲？有没有职业技能能硬扛？",
        "你提到的那个能硬扛的职业技能，满级冷却和队友再次获得的间隔分别是多少？",
        "极限模式需要多少 AUT 以及各阶段 HP 是多少？",
    ],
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
            usage_payload=usage_payload,
            e2e_ms=e2e_ms,
            user_ttft_ms=user_ttf_ms,
            error=error_message,
        )
        results.append(result)

    return results


def write_scenario(id: str, results: list[EvalCacheTurnResult]) -> list[str]:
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

    llm_count = sum(turn.usage_payload.llm_calls for turn in results)
    all_llm_spans = [
        span
        for turn in results
        for span in turn.usage_payload.spans
        if span.get("kind") == "llm"
    ]
    total_input = sum(span.get("input_tokens") or 0 for span in all_llm_spans)
    total_cached = sum(span.get("cached_tokens") or 0 for span in all_llm_spans)
    total_output = sum(span.get("output_tokens") or 0 for span in all_llm_spans)
    total_hit_rate = f"{total_cached / total_input:.1%}" if total_input > 0 else 0.0

    actual_cost = _cost(total_input, total_cached, total_output)
    no_cache_cost = _cost(total_input, 0, total_output)
    lines = [
        f"# 场景:{id}",
        f"- 模型： {model} | 单价(CNY/1M):input={uncached_input_price:.2f} / cached={cached_input_price:.2f} / output={output_price:.2f}",
        f"- 总轮数:{len(results)}|总LLMS调用:{llm_count}|未缓存输入:{(total_input - total_cached):,}|缓存输入:{total_cached:,}|缓存命中率:{total_hit_rate}|输出:{total_output:,}",
        f"- 实际总成本:￥{actual_cost:.4f}|无缓存全价:￥{no_cache_cost:.4f}|节省:{((no_cache_cost - actual_cost)/no_cache_cost if no_cache_cost else 0):.1%}",
        "## 逐轮汇总",
    ]

    lines.append(
        "| Turn | 问题 | LLM次 | Input | Cached | Uncached | Hit% | Output | User TTFT(ms) | E2E(ms) | 实际成本(CNY) | 节省(%) | 备注 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    results.sort(key=lambda k: k.turn_no)
    for turn in results:
        turn_no = turn.turn_no
        q_summary = turn.question.replace("\n", "").replace(" ", "")
        q_summary = q_summary[:18]

        usage_payload = turn.usage_payload

        turn_llm_spans = [
            span for span in turn.usage_payload.spans if span.get("kind") == "llm"
        ]
        _input = sum(span.get("input_tokens") or 0 for span in turn_llm_spans)
        _cached = sum(span.get("cached_tokens") or 0 for span in turn_llm_spans)
        _output = sum(span.get("output_tokens") or 0 for span in turn_llm_spans)
        cost = _cost(_input, _cached, _output)
        full_cost = _cost(_input, 0, _output)

        turn_line = [
            str(turn_no),
            q_summary,
            str(usage_payload.llm_calls),
            f"{_input:,}",
            f"{_cached:,}",
            f"{_input-_cached:,}",
            f"{_cached/_input:.1%}" if _input > 0 else "-",
            f"{_output:,}",
            f"{turn.user_ttft_ms:.2f}" if turn.user_ttft_ms is not None else "-",
            f"{turn.e2e_ms:,}" if turn.e2e_ms is not None else "-",
            f"{cost:.4f}",
            f"{((full_cost-cost)/full_cost if full_cost else 0.0):.1%}",
            f"{turn.error if turn.error is not None else "-"}",
        ]

        lines.append("|" + " | ".join(turn_line) + "|")

    lines.append("## 单次span")
    lines.append(
        "| Turn-Step | Input | Cached | Uncached | Hit% | Output | TTFT(ms) | Duration(ms) | Finish |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for turn in results:
        turn_no = turn.turn_no
        turn_llm_spans = [
            span for span in turn.usage_payload.spans if span.get("kind") == "llm"
        ]
        for span_no, span in enumerate(turn_llm_spans, start=1):
            _input, _cached, _output = (
                span.get("input_tokens") or 0,
                span.get("cached_tokens") or 0,
                span.get("output_tokens") or 0,
            )
            duration_ms = span.get("duration_ms")
            ttft_ms = span.get("ttft_ms")

            span_line = [
                f"T{turn_no}-S{span_no}",
                f"{_input:,}",
                f"{_cached:,}",
                f"{_input-_cached:,}",
                f"{_cached/_input:.1%}" if _input > 0 else "-",
                f"{_output:,}",
                f"{span.get("ttft_ms"):.2f}" if ttft_ms else "-",
                f"{duration_ms:.2f}" if duration_ms else "-",
                f"{span.get("finish_reason")}",
            ]

            lines.append("|" + " | ".join(span_line) + "|")

    return lines


async def main():
    sem = asyncio.Semaphore(3)

    conversation_manager = ConversationManager()
    llm_client = LLMClient()

    orchestrator = Orchestrator(
        llm_client=llm_client,
        conversation_manager=conversation_manager,
        trace_dir=".eval_traces/p2",
    )

    async def work(id, query_list):
        async with sem:
            scenario_results = await run_scenario(
                id=id, query_list=query_list, orchestrator=orchestrator
            )
            return id, scenario_results

    eval_tasks = [work(id, query_list) for id, query_list in SCENARIOS.items()]
    result_tuples: list[tuple[str, list[EvalCacheTurnResult]]] = await asyncio.gather(
        *eval_tasks
    )

    out_path = Path(
        f"my_eval/eval_result/cache_result_{time.strftime("%Y-%m-%d_%H%M%S")}.md"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md_list = []
    for id, results in result_tuples:
        lines = write_scenario(id, results)
        md = "\n".join(lines)
        print(md)
        md_list.append(md)

    out_path.write_text("\n\n---\n\n".join(md_list), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
