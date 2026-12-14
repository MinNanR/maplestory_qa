"""BOSS 数值数据层：只读访问 db/robot.db 的 boss_info 表。

设计要点：
- **只读**打开（mode=ro），本模块永不写库；
- 首次调用时一次性把 93 行读进内存并建三个索引（名字 / 基础名 / 别名），
  之后所有查询都是纯内存操作 —— 不在工具调用路径上碰 SQLite；
- 数值一律解析成 float/int，展示时由 `build_boss_info_chunk` 展开成完整数字
  （模型对 T/B/M 这类缩写判断不可靠）。

数据约定（与 `_build_stages` 一致）：
- `+` 分隔**阶段**；`/` 用于"同阶段内多个实体"（目前只有卡琳这类多实体 BOSS）；
- `*N` 表示 N 个同类实体；
- 第二行形如 `护盾(...)` 时，是逐阶段的护盾值。
"""

import contextlib
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import sqlite3
from sqlite3 import Connection
from difflib import get_close_matches


@dataclass(frozen=True)
class Stage:
    index: int  # 第几阶段（从 1 开始）
    level: int  # 该阶段等级
    hp_phase: float  # 该阶段总血量
    hp_parts: tuple[tuple[float, int], ...]  # (单个实体血量, 实体数量)
    arc: int | None = None  # 该阶段 ARC 要求
    aut: int | None = None  # 该阶段 AUT 要求
    hp_shield: int | None = None  # 该阶段护盾


@dataclass(frozen=True)
class BossRow:
    id: int  # boss_info.id（structured 里回传给评测用）
    name: str  # 扎昆(普通)
    base: str  # 扎昆
    difficulty: str | None  # 普通
    hp_raw: str  # 12.6M(5.6M+7M)   ← 原文，只进 structured，不进正文
    total_hp: float  # 总血量（解析值）
    stages: tuple[Stage, ...]
    physical_defense: int
    magical_defense: int
    element_reduction: str
    claim_limit: str
    reward: int | None = None



_DB = Path("db/robot.db")
_ROWS: list[BossRow] | None = None
_BY_NAME: dict[str, BossRow] = {}  # "扎昆(普通)" -> row
_BY_BASE: dict[str, list[BossRow]] = {}  # "扎昆"      -> [简单, 普通, 混沌]
_ALIAS: dict[str, str] = {}  # "E扎"      -> "扎昆(简单)"



KILO = 1_000
MILLION = 1000 * KILO
BILLION = 1000 * MILLION
TRILLION = 1000 * BILLION
QUADRILLION = 1000 * TRILLION

numbers = {
    "K": KILO,
    "k": KILO,
    "M": MILLION,
    "m": MILLION,
    "B": BILLION,
    "b": BILLION,
    "T": TRILLION,
    "t": TRILLION,
    "Q": QUADRILLION,
    "q": QUADRILLION,
}


NUMBER_RE = "(.*?)([KkMmBbTtQq])"


def _parse_number(hp_number_str: str) -> float:
    number_m = re.match(NUMBER_RE, hp_number_str)
    if not number_m:
        return 0
    base, unit = float(number_m.group(1)), number_m.group(2)
    return base * numbers[unit]


def _split_name(name_str: str) -> tuple[str, str]:
    m = re.match(r"(.*)\((.*)\)", name_str)
    if m:
        return m.group(1), m.group(2)
    else:
        return name_str, "普通"


def _build_stages(info: dict[str, str]) -> list[Stage]:
    hp_str = info["hp"]
    level_str = info["level"]
    arc_str = info["arc"]
    aut_str = info["aut"]
    shield_str = None

    if "\n" in hp_str:
        hp_lines = hp_str.split("\n")
        hp_str, shield_str = hp_lines[0], hp_lines[1]

    m = re.match(r"(.*?)\((.*)\)", hp_str)
    if not m:
        # 不是这种格式的话，就只有1P，全部信息都不需要分割
        hp = _parse_number(hp_str)
        stage = Stage(
            index=1,
            level=int(level_str),
            hp_phase=hp,
            hp_parts=((hp, 1),),
            arc=int(arc_str) if arc_str else None,
            aut=int(aut_str) if aut_str else None,
            hp_shield=int(shield_str) if shield_str else None,
        )
        return [stage]

    total_hp_str, part_hp_str = m.group(1), m.group(2)
    total_hp = _parse_number(total_hp_str)

    if "/" in hp_str:
        sub_hp_str_arr = part_hp_str.split("/")
    else:
        sub_hp_str_arr = part_hp_str.split("+")

    # 以血量字串有多少段判定有多少P
    phase_count = len(sub_hp_str_arr)

    if "/" in level_str:
        level_arr = [int(l) for l in level_str.split("/")]
    else:
        level_arr = [int(level_str)] * phase_count

    if arc_str:
        if "/" in arc_str:
            arc_arr = [int(a) for a in arc_str.split("/")]
        else:
            arc_arr = [int(arc_str)] * phase_count
    else:
        arc_arr = [None] * phase_count

    if aut_str:
        if "/" in aut_str:
            aut_arr = [int(a) for a in aut_str.split("/")]
        else:
            aut_arr = [int(aut_str)] * phase_count
    else:
        aut_arr = [None] * phase_count

    if shield_str:
        shield_m = re.match(r".*\((.*)\)", shield_str)
        if shield_m:
            shield_str = shield_m.group(1)
            if "/" in shield_str:
                shield_arr = [_parse_number(a) for a in shield_str.split("/")]
            else:
                shield_arr = [_parse_number(shield_str)] * phase_count
        else:
            shield_arr = [None] * phase_count
    else:
        shield_arr = [None] * phase_count

    stage_list: list[Stage] = []
    for idx, hp, level, arc, aut, shield in zip(
        range(1, phase_count + 1),
        sub_hp_str_arr,
        level_arr,
        arc_arr,
        aut_arr,
        shield_arr,
    ):
        hp_phase = 0
        hp_parts = []
        # 每个 "+ 项" 是一个实体；"*N" 表示 N 个同类实体。
        # 必须按"实体自身血量 × 数量"累加，不能存累加值 —— 否则第二项会把
        # 前一项也算进去（卡琳阶段 3 就踩过这个坑）。
        for part_hp in hp.split("+"):
            part_m = re.match(r"(.*?[KkMmBbTtQq])\*(\d+)", part_hp)
            if part_m:
                unit_hp, multi = _parse_number(part_m.group(1)), int(part_m.group(2))
                hp_parts.append((unit_hp, multi))
                hp_phase += unit_hp * multi
            else:
                value = _parse_number(part_hp)
                hp_parts.append((value, 1))
                hp_phase += value

        stage = Stage(
            index=idx,
            level=level,
            hp_phase=hp_phase,
            hp_parts=hp_parts,
            arc=arc,
            aut=aut,
            hp_shield=shield,
        )
        stage_list.append(stage)
    return stage_list


def _alias_index(conn: Connection) -> dict[str, str]:
    sql = "select t1.boss_nick_name, t2.boss_name from boss_nickname t1 left join boss_info t2 on t1.boss_id = t2.id"
    cur = conn.execute(sql)
    alias_index = {}
    for row in cur.fetchall():
        nick_name, boss_name = row[0], row[1]
        alias_index[nick_name] = boss_name
    return alias_index


def _get_boss_rows(conn: Connection) -> list[BossRow]:
    sql = f"select id, boss_name, hp, level, physical_defense, magical_defense, element_reduction, arc, aut, reenter_interval, claim_limit, reward from boss_info"

    fields = [
        "id",
        "boss_name",
        "hp",
        "level",
        "physical_defense",
        "magical_defense",
        "element_reduction",
        "arc",
        "aut",
        "reenter_interval",
        "claim_limit",
        "reward",
    ]
    cur = conn.execute(sql)
    raw_data = [
        {field: row[i] for i, field in enumerate(fields)} for row in cur.fetchall()
    ]

    boss_row_list = []
    for item in raw_data:
        base_name, difficulty = _split_name(item["boss_name"])
        stages = _build_stages(item)
        total_hp = sum([s.hp_phase for s in stages])
        element_reduction = int(item["element_reduction"]) if "element_reduction" in item else 0
        boss_row = BossRow(
            id=item["id"],
            name=item["boss_name"],
            base=base_name,
            difficulty=difficulty,
            hp_raw=item["hp"],
            total_hp=total_hp,
            stages=tuple(stages),
            physical_defense=int(item["physical_defense"]),
            magical_defense=int(item["magical_defense"]),
            element_reduction="有" if element_reduction == 1 else "无",
            claim_limit=item["claim_limit"],
            reward=item["reward"]
        )
        boss_row_list.append(boss_row)
    return boss_row_list


def _ensure_loaded():
    """首次调用时把 boss_info 全表读进内存并建索引；之后不再查库。"""
    global _ROWS, _BY_NAME, _BY_BASE, _ALIAS
    if _ROWS:
        return
    
    with contextlib.closing(sqlite3.connect(f"file:{_DB}?mode=ro", uri=True)) as conn:
        boss_rows = _get_boss_rows(conn)
        alias_index = _alias_index(conn)
    
    _ROWS = boss_rows
    _BY_NAME = {row.name: row for row in boss_rows}
    
    by_base: dict[str, list[BossRow]] = {}
    for row in boss_rows:
        base_name = row.base
        base_list = by_base.get(base_name, [])
        base_list.append(row)
        by_base[base_name] = base_list
    _BY_BASE = by_base
    
    _ALIAS = alias_index
            
    
    


    

def _multi(s) -> bool:
    return len(s.hp_parts) > 1 or any(c > 1 for _, c in s.hp_parts)

def _num(v) -> str:
    return f"{int(round(v)):,}"

def _hp_expr(s) -> str:
    return " + ".join(f"{_num(u)} × {c}" if c > 1 else _num(u) for u, c in s.hp_parts)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------
def retrieve_boss_info(name) -> tuple[list[BossRow] | None, list[str]]:
    """按名称取 BOSS 行；返回 (行列表, 相近候选)。

    解析顺序：**全名** → **社区简称/别名** → **基础名（返回该 BOSS 的所有难度）** → 相近候选。
    未命中时行列表为 None、候选最多 3 个；提示文案由工具层负责。
    """
    _ensure_loaded()

    if name in _BY_NAME:
        return [_BY_NAME[name]], []

    if name in _ALIAS:
        row = _BY_NAME.get(_ALIAS[name])
        return ([row] if row else None), []

    if name in _BY_BASE:
        return list(_BY_BASE[name]), []

    candidate = get_close_matches(name, list(_BY_BASE), 3, 0.6)
    return None, candidate


def rows_by_ids(ids) -> list[BossRow]:
    """按 `boss_info.id` 取行；不认识的 id 静默跳过（核验器会拿录制里的任意 id 调用）。

    用途：核验**旧录制**里的 BOSS 数值。那些录制的 `structured` 里只有
    `boss_ids`、还没有 `numbers`（`numbers` 是 W5 之后才写的），所以核验器
    需要一条"从 id 回到数值"的路。新录制不依赖它。
    """
    _ensure_loaded()
    wanted = {int(i) for i in (ids or [])}
    return [row for row in _ROWS if row.id in wanted]
    

def build_boss_info_chunk(row: BossRow) -> tuple[str, list[BossRow]]:
    """把一条 BOSS 数据渲染成注入文本；返回 (文本, 实际写入的行)。

    与 `build_knowledge_block` 同一契约：第二个值给 `structured` / 评测用。

    渲染规则：
    - 所有阶段取值**相同**的字段（等级/ARC/AUT）提到全局一行；
    - 有差异的字段下沉到各自阶段行（`阶段 N：HP …｜等级 …｜护盾 …`）；
    - 数字一律展开成完整整数（千分位），**不输出 T/B/M 原文** —— 模型对这些缩写判断不可靠。
    """
    stages = row.stages
    first = stages[0]
    detailed = len(stages) > 1 or any(_multi(s) for s in stages)

    uni_level = len({s.level for s in stages}) == 1
    uni_arc = len({s.arc for s in stages}) == 1
    uni_aut = len({s.aut for s in stages}) == 1

    lines = [f"【BOSS 数据｜{row.name}】"]
    if uni_level:
        lines.append(f"等级：{first.level}")
    lines.append(f"HP 总量：{_num(row.total_hp)}")

    if detailed:
        has_shield = any(s.hp_shield for s in stages)
        for s in stages:
            seg = [f"HP {_num(s.hp_phase)}" + (f"（{_hp_expr(s)}）" if _multi(s) else "")]
            if not uni_level:
                seg.append(f"等级 {s.level}")
            if not uni_arc:
                seg.append(f"ARC {s.arc if s.arc else '—'}")
            if not uni_aut:
                seg.append(f"AUT {s.aut if s.aut else '—'}")
            if has_shield:
                seg.append(f"护盾 {_num(s.hp_shield) if s.hp_shield else '—'}")
            lines.append(f"  阶段 {s.index}：" + "｜".join(seg))
    else:
        if first.arc:
            lines.append(f"ARC：{first.arc}")
        if first.aut:
            lines.append(f"AUT：{first.aut}")
        if first.hp_shield:
            lines.append(f"护盾：{_num(first.hp_shield)}")

    if detailed and uni_arc and first.arc:
        lines.append(f"ARC：{first.arc}")
    if detailed and uni_aut and first.aut:
        lines.append(f"AUT：{first.aut}")

    lines.append(
        f"物理防御：{row.physical_defense}　魔法防御：{row.magical_defense}"
        f"　属性抗性：{row.element_reduction}"
    )
    lines.append(f"入场限制：{row.claim_limit}")
    lines.append(
        f"奖励：{_num(row.reward)} 金币" if row.reward is not None else "奖励：未收录"
    )
    return "\n".join(lines), [row]


_FP_CACHE: tuple[tuple[float, int], dict] | None = None


def db_fingerprint() -> dict:
    """数据指纹：行数 / max(id) / 文件 sha1（按 mtime+size 缓存）。

    为什么需要：`db/robot.db` 是可变的。两次 run 的 code_hash / prompt_hash 相同、
    库不同时，分数差异无法解释 —— 指纹把"用的是哪份数据"钉进 meta。
    """
    global _FP_CACHE
    try:
        st = _DB.stat()
    except OSError:
        return {"path": str(_DB), "missing": True}

    key = (st.st_mtime, st.st_size)
    if _FP_CACHE is not None and _FP_CACHE[0] == key:
        return _FP_CACHE[1]

    digest = hashlib.sha1()
    with _DB.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)

    _ensure_loaded()
    rows = _ROWS or ()
    fp = {
        "path": str(_DB),
        "rows": len(rows),
        "max_id": max((r.id for r in rows), default=0),
        "size": st.st_size,
        "sha1": digest.hexdigest()[:16],
    }
    _FP_CACHE = (key, fp)
    return fp


def read_catalog() -> str:
    """返回全部 BOSS 的目录表（两列：BOSS 名称、可选难度）。

    名称那一列就是 `retrieve_boss_info` 的合法输入（基础名）；难度列用于拼全名。
    按基础名排序，保证同一份数据每次输出一致。
    """
    _ensure_loaded()

    head = "| BOSS名称 | 可选难度 |\n| -------- | -------- |\n"

    bodies = []
    for base in sorted(_BY_BASE):
        difficulties = "、".join(
            str(br.difficulty) for br in _BY_BASE[base] if br.difficulty
        )
        bodies.append(f"|{base}|{difficulties}|")

    return head + "\n".join(bodies)




if __name__=='__main__':
    _ensure_loaded()
    kaling = _BY_BASE.get("卡琳")
    for item in kaling:
        total_hp = item.total_hp
        caculate_hp = sum([s.hp_phase for s in item.stages])
        print(f"{item.difficulty}: {_num(total_hp)} | {_num(caculate_hp)}")