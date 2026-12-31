from backend.models import (
    AssistantMessage,
    ChatMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from backend.conversation import projection


def _make_turn(
    user_text: str,
    tool_outputs: list[tuple[str, str]],  # [(tool_call_id, tool_content), ...]
    answer_text: str | None = None,
    tool_name: str = "search_knowledge",
) -> list[ChatMessage]:
    """构造一轮标准对话：user -> assistant(tool_calls) -> tool* -> assistant(answer)。
    answer_text=None 时表示当前轮还在进行中（尚未生成最终回答）。
    """
    msgs: list[ChatMessage] = [UserMessage(content=user_text)]
    if tool_outputs:
        msgs.append(
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(id=call_id, name=tool_name, arguments="{}")
                    for call_id, _ in tool_outputs
                ],
            )
        )
        for call_id, content in tool_outputs:
            msgs.append(ToolMessage(tool_call_id=call_id, content=content))
    if answer_text is not None:
        msgs.append(AssistantMessage(content=answer_text))
    return msgs


policy = projection.HistoryPolicy(
    answer_turns=6,
    max_prompt_chars=102_400,
    max_total_tool_chars=100_000,
    fold_old_tool_messages=True,
    fold_keep_recent_groups=1,
    fold_tool_min_chars=500,
)

long_chunk = "【片段 1/1｜doc_id: kalos#5｜文档：卡洛斯】\n" + "A" * 800
short_chunk = "【片段 1/1｜doc_id: kalos#5｜文档：卡洛斯】\n" + "A" * 300


def test_newest_group_not_fold():
    """最新一轮超长ToolMessage不折叠"""
    raw_messages = _make_turn(user_text="kalos", tool_outputs=[("tc_1", long_chunk)])
    raw_target_message = next(
        m for m in raw_messages if m.role == "tool" and m.tool_call_id == "tc_1"
    )
    projected_messages = projection.build_message(raw_messages, policy=policy)
    projected_target_message = next(
        m for m in projected_messages if m.role == "tool" and m.tool_call_id == "tc_1"
    )
    assert projected_target_message.content == raw_target_message.content


def test_cited_chunk_keep():
    """历史旧轮中被引用的超长ToolMessage原样保留"""
    turn1 = _make_turn(
        "卡洛斯嘴炮怎么躲？", [("tc_1", long_chunk)], "看激光方向 [kalos#5]"
    )
    turn2 = _make_turn("那二阶段呢?", tool_outputs=[])
    raw_target_message = next(
        m for m in turn1 if m.role == "tool" and m.tool_call_id == "tc_1"
    )

    projected_messages = projection.build_message(turn1 + turn2, policy=policy)
    projected_target_message = next(
        m for m in projected_messages if m.role == "tool" and m.tool_call_id == "tc_1"
    )
    assert projected_target_message.content == raw_target_message.content


def test_uncited_message_fold():
    """历史旧轮未被引用的超长ToolMessage被折叠"""
    turn1 = _make_turn(
        "卡洛斯嘴炮怎么躲？", [("tc_1", long_chunk)], "看激光方向 [kalos#6]"
    )
    turn2 = _make_turn("那二阶段呢?", tool_outputs=[])
    raw_target_message = next(
        m for m in turn1 if m.role == "tool" and m.tool_call_id == "tc_1"
    )

    projected_messages = projection.build_message(turn1 + turn2, policy=policy)
    projected_target_message = next(
        m for m in projected_messages if m.role == "tool" and m.tool_call_id == "tc_1"
    )
    assert (
        projected_target_message.content != raw_target_message.content
        and projected_target_message.content.startswith("已折叠的历史工具输出")
    )


def test_min_chars_uncited_not_fold():
    """短ToolMessage不折叠"""
    turn1 = _make_turn(
        "卡洛斯嘴炮怎么躲？", [("tc_1", short_chunk)], "看激光方向 [kalos#6]"
    )
    turn2 = _make_turn("那第二阶段嗯", tool_outputs=[])
    raw_target_message = next(
        m for m in turn1 if m.role == "tool" and m.tool_call_id == "tc_1"
    )

    projected_messages = projection.build_message(turn1 + turn2, policy=policy)
    projected_target_message = next(
        m for m in projected_messages if m.role == "tool" and m.tool_call_id == "tc_1"
    )

    assert raw_target_message.content == projected_target_message.content


def test_original_message_unchanged():
    turn1 = _make_turn(
        "卡洛斯嘴炮怎么躲？", [("tc_1", long_chunk)], "看激光方向 [kalos#6]"
    )
    turn2 = _make_turn("那第二阶段嗯", tool_outputs=[])
    raw_target_message = next(
        m for m in turn1 if m.role == "tool" and m.tool_call_id == "tc_1"
    )

    projection.build_message(turn1 + turn2, policy=policy)
    assert raw_target_message.content == long_chunk

    not_fold_policy = projection.HistoryPolicy(
        answer_turns=6,
        max_prompt_chars=102_400,
        max_total_tool_chars=100_000,
        fold_old_tool_messages=False,
        fold_keep_recent_groups=1,
        fold_tool_min_chars=500,
    )

    projected_messages = projection.build_message(turn1 + turn2, policy=not_fold_policy)
    projected_target_message = next(
        m for m in projected_messages if m.role == "tool" and m.tool_call_id == "tc_1"
    )
    assert raw_target_message.content == projected_target_message.content
