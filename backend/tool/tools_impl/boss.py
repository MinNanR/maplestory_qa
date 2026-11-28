from backend.knowledge.boss_db import (
    build_boss_info_chunk,
    read_catalog,
    retrieve_boss_info as query_boss_rows,
)
from backend.knowledge.numeric import numeric_tokens
from backend.tool.dispatcher import ToolOutput, dispatcher

# 本模块对外暴露的工具名。回放校验靠它把 "boss 数据类" 从目录类里分出来 ——
# 与知识库的 RETRIEVAL_TOOL_NAMES 同一思路：工具改名时只改这一处。
BOSS_TOOL_NAMES = frozenset({"read_boss_catalog", "retrieve_boss_info"})


@dispatcher.register
def read_boss_catalog() -> ToolOutput:
    """列出本地 BOSS 数据库收录的全部 BOSS 与可选难度。

    何时用：
    - 不确定某个 BOSS 在数据库里的**写法**（基础名、别名、带哪种难度后缀）；
    - 用户用了俗称（"E扎"）或只说了难度，需要确认标准名称。
    何时不用：
    - 已经知道确切名称 → 直接 retrieve_boss_info，少一次往返；
    - 问打法、机制、攻略 → 数据库里没有，用检索工具。

    返回：两列表格「BOSS名称 | 可选难度」。**第一列就是 retrieve_boss_info 的输入**，
    请原样使用；要查某一档就拼成 `名称(难度)`。
    """
    text = (
        "本地 BOSS 数据库收录的条目（第一列是基础名，第二列是可选难度）：\n"
        f"{read_catalog()}\n"
        "用法：retrieve_boss_info('扎昆') 返回全部难度；"
        "retrieve_boss_info('扎昆(困难)') 只返回该难度。"
    )
    return ToolOutput(text=text)


@dispatcher.register
def retrieve_boss_info(boss_name: str) -> ToolOutput:
    """按名称查 BOSS 的**数值**数据：等级、HP、防御、属性抗性、ARC/AUT、入场限制、奖励。

    何时用：
    - 问某个 BOSS 的血量、等级、物防/魔防、需要的 ARC/AUT、能打几次、给多少金币；
    - 需要**分阶段**数值（多阶段 BOSS 的每阶段 HP、等级、护盾）。
    何时不用：
    - 问打法、机制、注意事项 → 用检索工具（数据库里只有数值）；
    - 问**入场条件**（前置任务、单人模式、各服名称差异）、别名、跨服/版本差异
      → 用检索工具；本工具的「入场限制」只是**每周/每天能打几次**，不等于入场条件；
    - 问职业、技能、补丁 → 用检索工具。

    能力边界：
    - 只覆盖本地 BOSS 数据库收录的条目；没有就是没有，不要用记忆补；
    - 输出里的数值已展开成完整数字（不是 2.25Q 这类缩写），引用时请照抄；
    - 工具写「未收录」的字段照实转述，不要猜。

    名称写法：
    - 全名：`扎昆(普通)`；
    - 基础名：`扎昆` → 返回该 BOSS 的**所有难度**（适合做难度对比）；
    - 社区简称：别名表里有的（如 `E扎`）也能认。
    名称不确定时先用 read_boss_catalog。

    Args:
        boss_name (string): BOSS 名称，全名 / 基础名 / 社区简称；不要附带多余描述
    """
    rows, candidate = query_boss_rows(boss_name)

    if rows:
        text = "\n\n---\n\n".join(build_boss_info_chunk(row)[0] for row in rows)
        return ToolOutput(
            text=text,
            # `numbers` 是"这次实际给了模型哪些数字"，供评测端核对答案里的数值出处。
            # 为什么要进 structured 而不是让核验器回查数据库：`db/robot.db` 是会变的
            # （且目前是未提交的工作区版本），回查当前库去核验旧录制，库一改结论就变。
            # 录制里存下这份清单，核验就是自洽的、可复现的。
            structured={
                "boss_ids": [row.id for row in rows],
                "numbers": numeric_tokens(text),
            },
        )

    if candidate:
        return ToolOutput(
            text=(
                f"没有找到名称为 `{boss_name}` 的 BOSS 数值记录，相近的有："
                f"{'、'.join(candidate)}。"
                "请原样使用名称，或用 read_boss_catalog 查看全部条目。"
            )
        )
    return ToolOutput(
        text=(
            f"没有找到名称为 `{boss_name}` 的 BOSS 数值记录。"
            "请先用 read_boss_catalog 查看收录的 BOSS 与难度。"
        )
    )
