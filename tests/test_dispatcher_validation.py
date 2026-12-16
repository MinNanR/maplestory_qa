import asyncio
from dataclasses import dataclass
import json
from typing import Literal

from backend.agent.execution import ToolExecutor
from backend.agent.loop import Budget, run_loop
from backend.conversation.manager import ConversationManager
from backend.models import ToolCall, ToolMessage, UserMessage
from backend.observability.trace import TurnContext, TurnTrace
from backend.tool.dispatcher import (
    ToolDispatcher,
    ToolCallRequest,
    ToolOutput,
    ToolCallResult,
)

tool_dispatcher = ToolDispatcher()

@dataclass(frozen=True)
class CompoundParam:
    param_a: int
    param_b: str = "b"

@tool_dispatcher.register
def test_tool_A(param_a: int, param_b: str = "b") -> str:
    """test tool

    Args:
        param_a (int): param a
        param_b (str): param b

    Returns:
        str: return value
    """
    return f"Tool A called with a={param_a}, b={param_b}"


@tool_dispatcher.register
def test_tool_B(param_l: Literal["option1", "option2"], max_chars: int = 999) -> str:
    """test tool B

    Args:
        param_l (Literal["option1", "option2"]]): param l
        max_chars (int): param max_chars

    Returns:
        str: return value
    """
    return f"Tool B called with l={param_l}, max_chars={max_chars}"

@tool_dispatcher.register
def test_tool_C() -> str:
    """test tool C

    Returns:
        str: return value
    """
    return "Tool C called with no parameters"


@tool_dispatcher.register
def test_tool_d(cp: CompoundParam) -> str:
    """test tool D

    Args:
        cp (CompoundParam): compound param

    Returns:
        str: return value
    """
    return f"Tool D called with a={cp.param_a}, b={cp.param_b}"


def _build_tool_call_request(
    tool_call_id: str, tool_name: str, params: str
) -> ToolCallRequest:
    """Build a ToolCallRequest for testing."""
    return ToolCallRequest(tool_call_id=tool_call_id, name=tool_name, params=params)


def test_dispatch():
    # test bad JSON params
    bad_json_params = "{bad_json"
    bad_json_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "bad_json_tool_call_id", "test_tool_A", bad_json_params
        )
    )
    assert (
        not bad_json_result.succeeded
        and "工具调用参数不是合法的 JSON 字符串" in bad_json_result.error_msg
    ), f"Expected failure for bad JSON params, got: {bad_json_result}"

    # test invalid dict JSON
    invalid_dict_params = "[1,2]"
    invalid_dict_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "invalid_dict_tool_call_id", "test_tool_A", invalid_dict_params
        )
    )
    assert (
        not invalid_dict_result.succeeded
        and "工具调用参数不是合法的 JSON 对象" in invalid_dict_result.error_msg
    ), f"Expected failure for invalid dict JSON, got: {invalid_dict_result}"

    # test empty string
    empty_string_params = ""
    empty_string_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "empty_string_tool_call_id", "test_tool_C", empty_string_params
        )
    )
    assert (
        empty_string_result.succeeded
    ), f"Expected success for empty string, got: {empty_string_result}"

    # test missing required parameter
    missing_required_params = "{\"param_b\": \"b\"}"
    missing_required_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "missing_required_tool_call_id", "test_tool_A", missing_required_params
        )
    )
    assert (
        not missing_required_result.succeeded
        and "param_a" in missing_required_result.error_msg
    ), f"Expected failure for missing required parameter, got: {missing_required_result}"

    # test wrong type parameter
    wrong_type_params = "{\"param_a\": \"not_an_int\", \"param_b\": \"b\"}"
    wrong_type_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "wrong_type_tool_call_id", "test_tool_A", wrong_type_params
        )
    )
    assert (
        not wrong_type_result.succeeded
        and "param_a" in wrong_type_result.error_msg
    ), f"Expected failure for wrong type parameter, got: {wrong_type_result}"
    
    # test invalid literal parameter
    invalid_literal_params = "{\"param_l\": \"invalid_option\", \"max_chars\": 100}"
    invalid_literal_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "invalid_literal_tool_call_id", "test_tool_B", invalid_literal_params
        )
    )
    assert (
        not invalid_literal_result.succeeded
        and "param_l" in invalid_literal_result.error_msg
    ), f"Expected failure for invalid literal parameter, got: {invalid_literal_result}"
    
    # test parameter fix ("3" -> 3)
    fix_params = "{\"param_a\": \"3\", \"param_b\": \"b\"}"
    fix_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "fix_tool_call_id", "test_tool_A", fix_params
        )
    )
    assert (
        fix_result.succeeded
    ), f"Expected success for parameter fix, got: {fix_result}"
    
    # test compound parameter
    compound_params = "{\"cp\": {\"param_a\": 5, \"param_b\": \"b\"}}"
    compound_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "compound_tool_call_id", "test_tool_d", compound_params
        )
    )
    assert (
        compound_result.succeeded
    ), f"Expected success for compound parameter, got: {compound_result}"
    
    
    # test hidden parameter (max_chars) is accepted and passed to the tool
    hidden_param_params = "{\"param_l\": \"option1\", \"max_chars\": 500}"
    hidden_param_result = tool_dispatcher.dispatch(
        _build_tool_call_request(
            "hidden_param_tool_call_id", "test_tool_B", hidden_param_params
        )
    )
    assert (
        hidden_param_result.succeeded
        and "max_chars=999" in hidden_param_result.content
    ), f"Expected success for hidden parameter, got: {hidden_param_result}"    




class _FakeHealingLLM:
    """极简假 LLM：按轮次脚本输出 tool_calls 或纯文本，并记录每轮收到的 messages。"""

    def __init__(self, script: list[tuple[str, list[ToolCall]]]):
        self._script = list(script)
        self.recorded_messages: list[list] = []

    async def stream_chat_with_tools(self, *, messages, tools, span, tool_acc):
        self.recorded_messages.append(list(messages))
        text, tool_calls = self._script.pop(0)
        for idx, tc in enumerate(tool_calls):
            tool_acc[idx] = tc
        if text:
            yield text

    async def stream_chat(self, *, messages, span):
        self.recorded_messages.append(list(messages))
        text, _ = self._script.pop(0)
        if text:
            yield text


async def test_self_healing_loop():
    heal_dispatcher = ToolDispatcher()
    executed_calls: list[tuple[str, str]] = []

    @heal_dispatcher.register
    def query_boss(name: str, difficulty: Literal["normal", "hard"]) -> str:
        """查询冒险岛 BOSS 信息。

        Args:
            name (str): BOSS 名称
            difficulty (Literal["normal", "hard"]): 难度枚举
        """
        executed_calls.append((name, difficulty))
        return f"BOSS {name} ({difficulty}) HP=100T"

    fake_llm = _FakeHealingLLM(
        [
            # 第 1 轮：故意传非法枚举 difficulty="地狱"
            (
                "",
                [
                    ToolCall(
                        id="call_bad",
                        name="query_boss",
                        arguments='{"name": "黑魔法师", "difficulty": "地狱"}',
                    )
                ],
            ),
            # 第 2 轮：收到报错 ToolMessage 后修正为 difficulty="hard"
            (
                "",
                [
                    ToolCall(
                        id="call_ok",
                        name="query_boss",
                        arguments='{"name": "黑魔法师", "difficulty": "hard"}',
                    )
                ],
            ),
            # 第 3 轮：给出最终答案
            ("黑魔法师 hard 难度查询完成，血量 100T。", []),
        ]
    )

    conv_id = "conv_self_heal"
    cm = ConversationManager()
    cm.add_message(conv_id, UserMessage(content="黑魔法师困难难度多少血？"))

    turn = TurnContext(
        conversation_id=conv_id,
        request_id="req_self_heal",
        trace=TurnTrace(request_id="req_self_heal", conversation_id=conv_id),
    )
    executor = ToolExecutor(dispatcher=heal_dispatcher)
    budget = Budget(max_steps=4, max_tool_chars=30_000, max_wall_s=60.0, steps_remaining=4)

    events: list[tuple[str, object]] = []
    async for ev in run_loop(cm=cm, llm=fake_llm, executor=executor, turn=turn, budget=budget):
        events.append(ev)

    # 1) 工具结果事件：第 1 轮失败、第 2 轮成功，且无 error 事件中断
    tool_results = [payload for name, payload in events if name == "tool_result"]
    assert len(tool_results) == 2, f"Expected 2 tool_result events, got {len(tool_results)}"
    assert tool_results[0].succeeded is False, f"Round 1 should fail: {tool_results[0]}"
    assert tool_results[1].succeeded is True, f"Round 2 should succeed: {tool_results[1]}"
    assert not any(name == "error" for name, _ in events), "Unexpected error event in loop"

    # 2) 第 2 轮发给模型的 messages 中包含指向 call_bad 的结构化报错 ToolMessage
    assert len(fake_llm.recorded_messages) == 3, (
        f"Expected 3 LLM calls, got {len(fake_llm.recorded_messages)}"
    )
    round2_tool_msgs = [
        m
        for m in fake_llm.recorded_messages[1]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_bad"
    ]
    assert len(round2_tool_msgs) == 1, "Missing ToolMessage for failed call_bad"
    err_content = round2_tool_msgs[0].content
    assert "difficulty" in err_content and "请修正上述参数" in err_content, (
        f"Unexpected validation feedback: {err_content}"
    )
    assert "pydantic.dev" not in err_content, f"Noise URL leaked into feedback: {err_content}"

    # 3) 真实工具函数只执行过 1 次（第 1 轮在校验层被拦下）
    assert executed_calls == [("黑魔法师", "hard")], f"Unexpected tool executions: {executed_calls}"

    # 4) 最终产出第 3 轮文本答案
    assert "黑魔法师 hard 难度查询完成" in turn.answer, f"Unexpected final answer: {turn.answer}"


if __name__ == "__main__":
    test_dispatch()
    asyncio.run(test_self_healing_loop())
    print("All tests passed.")