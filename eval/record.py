"""录制契约：runner 与 metrics 之间唯一的数据形状。

设计约定
--------
1. **录制自包含**：CaseRecord.case 是当时的用例快照（含逐轮期望）。metrics 只读录制
   就能算分，不需要重新加载用例集 —— 否则用例集一改，历史 run 的分数就会漂移。
2. **失败也要有记录**：CaseRecord.status / TurnRecord.error 让 metrics 能区分
   "没跑" 和 "跑失败"。
3. **meta 是环境指纹**：回答"两次 run 之间分数为什么变"。
   注意白名单取值，绝不 dump 全量 settings（会写入 llm_api_key）。
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TurnRecord:
    turn_idx: int
    request_id: str
    query: str
    answer: str
    error: str | None = None
    injected_chunk_ids: list[str] = field(default_factory=list)
    injected_doc_ids: list[str] = field(default_factory=list)
    # 注入片段的**文本**（不是指标结果）：录制自带证据，改锚点/加指标时无需重跑 LLM。
    injected_chunk_texts: list[str] = field(default_factory=list)
    did_retrieve: bool = False
    latency_ms: float = 0.0
    ttft_ms: float | None = None

    # token / 成本：来自 usage 事件。None = 未知（不要与 0 混）
    llm_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_estimated: bool = False          # 有 span 的 token 是估算值
    spans: list[dict] = field(default_factory=list)   # 每 span 摘要（name/kind/tokens/duration）
    finish_reason: str | None = None  # 终止原因（budget / no_tool_calls / over_budget / user_cancel）


@dataclass
class CaseRecord:
    case: dict                    # 用例快照（asdict(Case)，含逐轮期望）
    turns: list[TurnRecord]
    status: str = "ok"            # "ok" | "error"


@dataclass
class RunRecord:
    run_id: str
    started_at: str
    meta: dict
    cases: list[CaseRecord]


def record_run(run_record: RunRecord, save_dir: str) -> Path:
    p = Path(f"{save_dir}/{run_record.run_id}.json")
    p.parent.mkdir(parents=True, exist_ok=True)

    with open(p.resolve(), "w", encoding="utf-8") as f:
        json.dump(asdict(run_record), f, ensure_ascii=False, indent=2)

    return p


def load_run(path: str | Path) -> RunRecord:
    """读回录制。metrics 的两个入口（内存直传 / 读文件）都走同一形状。"""
    p = Path(path)
    if p.is_dir():
        found = sorted(p.glob("*.json"))
        if len(found) != 1:
            raise ValueError(f"{p} 下应有且仅有一个 run json，实际 {len(found)} 个")
        p = found[0]

    raw = json.loads(p.read_text(encoding="utf-8"))
    return RunRecord(
        run_id=raw["run_id"],
        started_at=raw["started_at"],
        meta=raw.get("meta") or {},
        cases=[
            CaseRecord(
                case=c["case"],
                status=c.get("status", "ok"),
                turns=[
                    TurnRecord(
                        turn_idx=t["turn_idx"],
                        request_id=t.get("request_id", ""),
                        query=t.get("query", ""),
                        answer=t.get("answer", ""),
                        error=t.get("error"),
                        injected_chunk_ids=t.get("injected_chunk_ids") or [],
                        injected_doc_ids=t.get("injected_doc_ids") or [],
                        injected_chunk_texts=t.get("injected_chunk_texts")
                        or t.get("context_recall")      # 兼容旧录制里那个名字
                        or [],
                        did_retrieve=bool(t.get("did_retrieve")),
                        latency_ms=float(t.get("latency_ms") or 0.0),
                        ttft_ms=t.get("ttft_ms"),
                        llm_calls=t.get("llm_calls"),
                        input_tokens=t.get("input_tokens"),
                        output_tokens=t.get("output_tokens"),
                        usage_estimated=bool(t.get("usage_estimated")),
                        spans=list(t.get("spans") or []),
                        finish_reason=t.get("finish_reason"),
                    )
                    for t in c.get("turns", [])
                ],
            )
            for c in raw.get("cases", [])
        ],
    )


# ---------------------------------------------------------------------------
# 环境指纹
# ---------------------------------------------------------------------------

# 影响行为的配置项白名单。刻意不用 settings.model_dump()：
# 那会把 llm_api_key 写进录制文件里。
SNAPSHOT_SETTINGS = (
    "llm_provider",
    "llm_model",
    "llm_base_url",
    "retrieval_top_docs",
    "chunk_top_k",
    "chunk_min_chars",
    "chunk_max_chars",
    "knowledge_max_chars",
    "knowledge_pool_max_docs",
    "llm_stream_include_usage",
    # 工具化之后新增的行为开关：不记进 meta，两次 run 的差异就无法解释
    # （max_tool_rounds 直接决定"模型有没有机会走到检索那一步"）
    "max_tool_rounds",
    "tool_timeout_s",
    "max_tool_chars",
    "max_chars_per_tool_call",
    "max_wall_s",
    "answer_turns_projection",
    "max_tool_chars_projection",
    "max_prompt_chars",
    "chunk_search_top_n_docs",
    "chunk_search_per_doc",
    "heading_alpha"
)

# 价目快照：只存 token、不把金额写进 span，所以单价必须随 run 一起存下来，
# 否则历史 run 的成本无法按当时的价目复算。
SNAPSHOT_PRICING = (
    "llm_price_input_per_mtok",
    "llm_price_cached_per_mtok",
    "llm_price_output_per_mtok"
)


def _git(*args: str) -> str | None:
    """跑一条 git 命令；git 不可用/不在仓库里/命令失败都返回 None（不抛异常）。"""
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _tool_schema_fingerprint() -> str:
    """全部工具定义的稳定指纹（name + description + parameters）。

    build_schema() 依赖 `import backend.tool.tools_impl` 的**注册副作用**，
    所以这里显式 import —— 否则会拿到一张空表，而空表的 hash 看起来完全"正常"，
    是最难发现的一种失败。因此注册表为空时直接报错，不静默继续。
    按 name 排序：注册顺序变了不该改变指纹（那只是实现细节，不是 prompt 内容）。
    """
    import backend.tool.tools_impl  # noqa: F401 - 触发工具注册
    from backend.tool.dispatcher import dispatcher

    schema = dispatcher.build_schema()
    if not schema:
        raise RuntimeError("工具注册表为空（tools_impl 的注册没有生效？）")
    funcs = sorted(schema, key=lambda s: s["function"]["name"])
    return json.dumps(funcs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_hash() -> str | None:
    """当前 prompt 的指纹。改了 prompt 之后，历史 run 的分数才解释得清。

    组成 = 系统提示词 + **全部工具定义**。

    为什么工具定义必须进指纹：工具 description 是模型做工具选择的直接依据，
    它和 system prompt 一样是 prompt 的一部分。只 hash 系统提示词的话，
    "改了一句工具描述、分数掉了 15%" 这种事在历史 run 里完全看不出来。

    （旧版拼的是 `backend.analysis.query_analyzer.SYSTEM_PROMPT` —— 那条链路
    已经不在编排里了，继续把它混进指纹只会让无关文件的改动污染指纹。）
    """
    try:
        from backend.prompts.system import get_system_message

        system_text = get_system_message().content
    except Exception as e:  # noqa: BLE001 - 指纹采集失败不该影响评测
        print(f"[WARN] 采集 prompt_hash 失败（系统提示词）：{e}")
        return None

    try:
        tools_text = _tool_schema_fingerprint()
    except Exception as e:  # noqa: BLE001
        # 刻意**不**降级成"只 hash 系统提示词"：那会产出一个看起来正常、
        # 但少了一半信息的指纹，比直接失败更难发现。
        print(f"[WARN] 采集 prompt_hash 失败（工具定义）：{e}")
        return None

    return _sha(system_text + "\x00" + tools_text)


def code_hash() -> str | None:
    """backend/ 与 eval/ 下 .py 文件内容的指纹（不依赖 git）。

    为什么还需要它：git_status_hash 只对 `git status --porcelain` 的输出取 hash，
    而那份输出仅含"路径 + 状态"，**不含内容** —— 同一个文件改两次，两次的
    git_status_hash 是一样的。本函数直接对文件内容取 hash，因此
    「没提交也能精确区分两次 run 的代码是否相同」。
    """
    parts: list[str] = []
    for sub in ("backend", "eval"):
        root = REPO_ROOT / sub
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except OSError:
                continue
            parts.append(f"{p.relative_to(REPO_ROOT).as_posix()}\x00{text}")
    if not parts:
        return None
    return _sha("\x01".join(parts))


def git_meta() -> dict:
    """git 指纹。

    只记 commit 是不够的：本仓库当前 HEAD 只有一个 "Initial commit"，而几乎所有
    代码都在工作区未提交 —— 两次 run 之间 commit 完全不变，光看它区分不出任何变化。
    所以额外记：
      - git_dirty：工作区是否有改动
      - git_status_hash：改动清单的指纹（"没提交也能区分两次 run 的代码是否一样"）
    """
    commit = _git("rev-parse", "--short", "HEAD")
    porcelain = _git("status", "--porcelain")
    return {
        "git_commit": commit,
        "git_commit_count": _git("rev-list", "--count", "HEAD"),
        "git_dirty": bool(porcelain) if porcelain is not None else None,
        "git_status_hash": _sha(porcelain) if porcelain else None,
    }


def _dir_fingerprint(root: Path) -> dict:
    """目录指纹：按相对路径排序后逐文件哈希（路径 + 内容）。"""
    files = sorted(p for p in root.rglob("*.md") if p.is_file())
    digest = hashlib.sha1()
    total = 0
    for p in files:
        data = p.read_bytes()
        total += len(data)
        digest.update(p.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(data)
    return {
        "path": str(root),
        "files": len(files),
        "bytes": total,
        "sha1": digest.hexdigest()[:16],
    }


def data_sources_meta() -> dict:
    """可变数据资产的指纹（代码、提示词之外的第三类输入）。

    code_hash 覆盖代码、prompt_hash 覆盖提示词，但**数据**同样是会改变答案的输入：
    `db/robot.db` 与 `knowledge/` 下的文档都可能变。没有这一项，两次 run 的
    code/prompt 相同时，只要数据变了，分数差异就无从解释。

    单个资产取不到时记 `error`，不让整个 meta 构建失败。
    """
    out: dict = {}
    try:
        from backend.knowledge.knowledge import DEFAULT_KNOWLEDGE_DIR

        out["knowledge"] = _dir_fingerprint(DEFAULT_KNOWLEDGE_DIR)
    except Exception as exc:  # noqa: BLE001
        out["knowledge"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        from backend.knowledge.boss_db import db_fingerprint

        out["boss_db"] = db_fingerprint()
    except Exception as exc:  # noqa: BLE001
        out["boss_db"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def build_meta(cases: list, extra: dict | None = None) -> dict:
    from backend.config import settings

    meta: dict = {
        **git_meta(),
        "cases_count": len(cases),
        "cases_hash": _cases_hash(cases),
        "prompt_hash": prompt_hash(),
        "code_hash": code_hash(),
        "settings": {k: getattr(settings, k, None) for k in SNAPSHOT_SETTINGS},
        "pricing": {k: getattr(settings, k, None) for k in SNAPSHOT_PRICING},
        # 数据指纹：与 code_hash / prompt_hash 并列，解释"同一份代码为什么分数不同"
        "data_sources": data_sources_meta(),
        "python": platform.python_version(),
        "platform": sys.platform,
    }
    if extra:
        meta.update(extra)
    return meta


def _cases_hash(cases: list) -> str:
    from eval.case import cases_hash

    return cases_hash(cases)
