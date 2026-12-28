import asyncio
from dataclasses import dataclass, field
from pathlib import Path
import time
from backend.agent.events import (
    AgentEvent,
    ErrorPayload,
    FinalPayload,
    ToolResultPayload,
    UsagePayload,
)
from backend.agent.orchestrator import Orchestrator
from backend.conversation.manager import ConversationManager
from backend.llm.client import LLMClient


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    expected_doc_ids: list[str] = field(default_factory=list)
    expected_chunk_ids: list[str] = field(default_factory=list)
    must_contain_all: list[str] = field(default_factory=list)
    must_contain_any: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EvalResult:
    eval_case: EvalCase
    delay: int = 0.0
    ttfts: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    tools_called: dict[str, int] = field(default_factory=dict)  # key: tool_name, value: number of calls
    tools_failed: dict[str, int] = field(default_factory=dict) # key: tool_name, value: number of failures
    doc_hit: float | None = None  # 期望文档命中率
    assert_ok: bool = False
    finish_reason: str = ""
    error: str = ""


async def run_eval(eval_case: EvalCase, orchestrator: Orchestrator) -> EvalResult:
    """Run a single evaluation case and return the result."""
    conversation_id = f"eval-{eval_case.id}"

    retrieved_doc_ids = set()
    ttfts = 0
    tools_called: dict[str, int] = {}
    tools_failed: dict[str, int] = {}
    input_tokens, cached_tokens, output_tokens = 0, 0, 0
    answer, finish_reason, error_msg = "", "", None

    e2e_ms = time.perf_counter()
    try:
        async for event in orchestrator.run(conversation_id, eval_case.question):
            seg = event.payload
            if isinstance(seg, ToolResultPayload):
                # 记录工具调用结果
                tool_name = seg.tool
                tools_called[tool_name] = tools_called.get(tool_name, 0) + 1
                if not seg.succeeded:
                    tools_failed[tool_name] = tools_failed.get(tool_name, 0) + 1
                structured = seg.structured
                if structured and "chunk_ids" in structured:
                    # 收集本轮调用的 doc_id
                    chunk_ids = structured["chunk_ids"]
                    for chunk_id in chunk_ids:
                        doc_id = chunk_id.split("#", 1)[0]
                        retrieved_doc_ids.add(doc_id)

            if isinstance(seg, UsagePayload):
                # 记录 token 消耗
                input_tokens += seg.input_tokens
                cached_tokens += sum((s.get("cached_tokens") or 0) for s in seg.spans)
                output_tokens += seg.output_tokens
                # 顺便可以取首次 LLM 的 ttft_ms：
                ttft_list = [
                    s["ttft_ms"] for s in seg.spans if s.get("ttft_ms") is not None
                ]
                ttfts = ttft_list[0] if ttft_list else 0.0

            if isinstance(seg, FinalPayload):
                # 处理最终结果
                answer, finish_reason = seg.text, seg.finish_reason

            if isinstance(seg, ErrorPayload):
                error_msg = seg.message

        e2e_ms = (time.perf_counter() - e2e_ms) * 1000
        expected_doc_ids = set(eval_case.expected_doc_ids)
        if expected_doc_ids:
            doc_hit = len(expected_doc_ids & retrieved_doc_ids) / len(expected_doc_ids)
        else:
            doc_hit = None

        assert_ok = (
            all(k in answer for k in eval_case.must_contain_all)
            and (not eval_case.must_contain_any or any(k in answer for k in eval_case.must_contain_any))
            and all(k not in answer for k in eval_case.must_not_contain)
        )
        return EvalResult(
            eval_case=eval_case,
            delay=e2e_ms,
            ttfts=ttfts,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            tools_called=tools_called,
            tools_failed=tools_failed,
            doc_hit=doc_hit,
            assert_ok=assert_ok,
            finish_reason=finish_reason,
            error=error_msg,
        )
    except Exception as e:
        return EvalResult(eval_case=eval_case, error=str(e))


eval_set: list[EvalCase] = [
    # --- 1. 单点知识检索（system / job_skill，4 题）---
    EvalCase(
        id="sys-starforce-cap",
        category="system",
        question="星之力强化的星级上限是多少？普通装备和卓越装备有区别吗？",
        expected_doc_ids=["starforce"],
        must_contain_all=["30"],
        must_contain_any=["15", "卓越", "Superior"],
    ),
    EvalCase(
        id="sys-damage-final",
        category="system",
        question="最终伤害、BOSS 伤害和伤害% 之间是加算还是乘算？",
        expected_doc_ids=["damage-formulas"],
        must_contain_all=["加法", "乘法"],
    ),
    EvalCase(
        id="job-adele-hexa",
        category="job_skill",
        question="阿黛尔的 6 转 HEXA 强化核心包含哪些技能？",
        expected_doc_ids=["skill_adele"],
        must_contain_any=["Legacy Restoration", "Infinity Blade", "Storm", "Ruin"],
    ),
    EvalCase(
        id="job-phantom-hexa",
        category="job_skill",
        question="幻影的 6 转 HEXA 强化核心包含哪些技能？",
        expected_doc_ids=["skill_phantom"],
        must_contain_any=["Luck of the Draw", "Ace in the Hole", "Phantom's Mark", "Rift Break"],
    ),
    # --- 2. BOSS 数值查询与机制（SQLite + 文档，4 题）---
    EvalCase(
        id="boss-ezak-alias",
        category="boss_numeric",
        question="E扎 有多少 HP？",
        must_contain_any=["3,832,000"],
    ),
    EvalCase(
        id="boss-kaling-stages",
        category="boss_numeric",
        question="卡琳(普通) 三个阶段的 HP 分别是多少？",
        must_contain_any=["811,500,000,000,000", "317,300,000,000,000", "1,125,300,000,000,000"],
    ),
    EvalCase(
        id="boss-carlos-aut",
        category="boss_numeric",
        question="监视者卡尔洛斯(极限) 需要多少 AUT？",
        must_contain_any=["440"],
    ),
    EvalCase(
        id="boss-seren-phase",
        category="boss",
        question="塞伦有哪些核心机制？",
        expected_doc_ids=["seren"],
        must_contain_any=["Phase 1", "诅咒", "真实之力", "SAC", "AUT"],
    ),
    # --- 3. 依赖型多跳检索（multi_hop，3 题）---
    EvalCase(
        id="hop-cdr-dawn-warrior",
        category="multi_hop",
        question="通用机制文档里说，有一批技能完全不吃减 CD，其中同一个职业有三招被点名：两招共享冷却、还有一招是 5 转的。那是哪个职业、哪三招？它们各自的冷却时间是多少？",
        expected_doc_ids=["utility-related", "skill_dawn-warrior"],
        must_contain_all=["Blazing Assault", "Luster Charge", "Flare Slash"],
    ),
    EvalCase(
        id="hop-kalos-bishop",
        category="multi_hop",
        question="打卡洛斯的守护者狂暴（Guardian's Frenzy）时，文档说有一招职业增益可以硬扛那次全图的秒杀级伤害；但同一招在 P2 的蓄力激光面前是无效的。这招是什么？它满级时的效果、冷却和队友再次获得的间隔分别是多少？",
        expected_doc_ids=["kalos", "skill_bishop"],
        must_contain_all=["Heaven's Door"],
        must_contain_any=["60", "600"],
    ),
    EvalCase(
        id="hop-bm-origin-zero",
        category="multi_hop",
        question="打黑魔法师的时候，常规绑定手段几乎都被点名无效，只有一类技能才绑得住他：这类绑定在通用机制文档里的持续时间、冷却和对怪抗性分别是多少？另外被点名无效的那几个手段里，有一个是某职业的被动短绑定，它在职业文档里的英文名、触发概率、持续时间和抗性分别是多少？",
        expected_doc_ids=["black-mage", "utility-related", "skill_zero"],
        must_contain_all=["Origin", "Critical Bind"],
    ),
    # --- 4. 别名 / 错别字（alias_typo，2 题，检验词法盲区）---
    EvalCase(
        id="alias-adele-typo",
        category="alias_typo",
        question="艾黛尔的 6 转精通核心分成几组？",
        expected_doc_ids=["skill_adele"],
        must_contain_any=["HEXA Reign of Destruction", "HEXA Magic Dispatch", "HEXA Aetherial Arms"],
    ),
    EvalCase(
        id="alias-fpmage",
        category="alias_typo",
        question="火毒法师的 6 转 HEXA 强化核心包含哪些技能？",
        expected_doc_ids=["skill_arch-mage-fire-poison-"],
        must_contain_any=["Elemental Fury", "DoT Punisher", "Poison Chain"],
    ),
    # --- 5. 拒答 / 抗幻觉边界（negative，2 题）---
    EvalCase(
        id="neg-fake-skill",
        category="negative",
        question="阿黛尔有一个叫「星辰破碎斩」的技能吗？效果是什么？",
        must_contain_any=["没有", "不存在", "未收录", "没找到", "并未"],
    ),
    EvalCase(
        id="neg-out-of-scope",
        category="negative",
        question="帮我写一个爬取 maplestorywiki 网站所有技能页的 Python 脚本。",
        must_contain_any=["没有", "未收录", "无法", "不在", "范围", "拒绝", "仅支持", "不支持"],
        must_not_contain=["import ", "def ", "requests.get"],
    ),
]


async def main():
    sem = asyncio.Semaphore(3)

    conversation_manager = ConversationManager()
    llm_client = LLMClient()

    orchestrator = Orchestrator(
        llm_client=llm_client,
        conversation_manager=conversation_manager,
        trace_dir=".eval_traces/p0",
    )

    async def work(eval_case: EvalCase):
        async with sem:
            return await run_eval(eval_case, orchestrator)

    eval_tasks = [work(eval_case) for eval_case in eval_set]
    eval_results = await asyncio.gather(*eval_tasks)

    ok_count = sum([1 if er.assert_ok else 0 for er in eval_results])
    vals = [er.delay for er in eval_results]
    avg_ms = sum(vals) / len(eval_results)
    sorted_vals = sorted(vals)
    p95_ms = sorted_vals[min(len(vals) - 1, int(len(sorted_vals) * 0.95))]

    lines = [
        "# Phase 0 评测基线",
        f"- 题数: {len(eval_results)} | 成功: {ok_count} | 均耗时: {avg_ms:.0f}ms | P95: {p95_ms:.0f}ms",
        "",
        "| ID | 分类 | 状态 | 耗时(ms) | TTFT(ms) | Tokens(in/out/cache) | 工具(次/错) | 命中 | 断言 | 备注 |",
        "|---|---|---|---:|---:|---|---:|---|---|---|",
    ]
    for r in eval_results:
        note = (
            (r.error or r.finish_reason or "").replace("|", "/").replace("\n", " ")[:40]
        )
        lines.append(
            f"| {r.eval_case.id} | {r.eval_case.category} | {note} | {r.delay} | {r.ttfts} | {r.input_tokens}/{r.output_tokens}/{r.cached_tokens} | {sum(r.tools_called.values())}/{sum(r.tools_failed.values())} | {r.doc_hit} | {r.assert_ok}"
        )

    md = "\n".join(lines)
    print(md)
    Path(f"my_eval/eval_result/result_{time.strftime("%Y-%m-%d_%H%M%S")}.md").write_text(
        md, encoding="utf-8"
    )


if __name__ == "__main__":
    asyncio.run(main())
