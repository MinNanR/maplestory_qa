from backend.tool.dispatcher import dispatcher, ToolOutput
from backend.knowledge.knowledge import (
    FolderMeta,
    parse_meta_file,
    # ,
    DEFAULT_KNOWLEDGE_DIR,
)
from backend.knowledge.retrieval import (
    retrieve_chunks_in_doc,
    retrieve_chunks,
    build_knowledge_block,
    build_sub_catalog,
    search_chunks,
    resolve_doc_id
)
from backend.config import settings
import json

# 会"检索知识库"的工具名集合。
# 刻意放在工具层而不是评测层：改名或新增检索工具时只改这一处 ——
# 否则 eval 里会残留一份过期的工具名表，指标无声失效。
RETRIEVAL_TOOL_NAMES = frozenset(
    {"search_knowledge", "retrieval_in_document", "retrieval_among_document"}
)


@dispatcher.register
def read_knowledge_catalog() -> str:
    """查看知识库的全部分类目录（每个分类的标题与内容概述）。

    何时用：不确定某个主题属于哪个分类，或需要确认知识库里收录了哪些内容时。
    何时不用：已经知道确切的 doc_id（直接调用检索工具更快）；
    与游戏无关的闲聊、写代码类问题（不要调用任何工具）。

    返回：分类列表（title / summary / folder）。**它不返回具体知识条目的 id** ——
    要拿到条目 id，请把这里的 folder 原样传给 read_knowledge_sub_catalog。
    """
    metas: list[FolderMeta] = []
    for meta_path in sorted(DEFAULT_KNOWLEDGE_DIR.rglob("meta.md")):
        metas.append(parse_meta_file(meta_path))

    catalog = [
        {"title": meta.title, "summary": meta.summary, "folder": meta.folder}
        for meta in metas
    ]

    return json.dumps(catalog, ensure_ascii=False)


@dispatcher.register
def read_knowledge_sub_catalog(
    folder: str, max_chars: int | None = settings.max_chars_per_tool_call
) -> str:
    """查看某个分类下的知识条目清单（条目 id、标题、描述、关键词）。

    何时用：已经知道大致分类，但不确定该读哪一篇具体文档时。
    何时不用：已经拿到确切的 doc_id（直接调用检索工具）；还不确定分类（先调用 read_knowledge_catalog）。

    返回：该分类下所有知识条目的 id 与说明。**返回的 id 就是后续检索工具要的
    doc_id**（retrieval_in_document 的 doc_id，或 retrieval_among_document 的 doc_ids 元素），
    请原样使用，不要改写。

    Args:
        folder (string): 分类文件夹名，必须原样取自 read_knowledge_catalog 返回的 folder 字段，不要自己拼写或猜测
    """
    dir = DEFAULT_KNOWLEDGE_DIR / folder / "meta.md"
    return build_sub_catalog(dir, max_chars=max_chars)


@dispatcher.register
def retrieval_in_document(
    doc_id: str,
    retrieval_texts: list[str],
    max_chars: int | None = settings.max_chars_per_tool_call,
) -> ToolOutput:
    """在**一个**指定文档内部，按关键词检回相关原文片段。

    何时用：已经拿到确切的 doc_id，需要该文档中与问题相关的原文
    （技能数值、机制说明、规则条文等）。
    何时不用：还不确定 doc_id（先用目录工具定位）；需要在多篇文档之间横向比较
    （改用 retrieval_among_document）。

    能力边界：**它不能跨文档搜索** —— 一次调用只覆盖 doc_id 指定的那一篇。

    Args:
        doc_id (string): 目标文档 id，必须原样取自目录工具返回的条目 id，不要自己拼写、猜测或改写
        retrieval_texts (list[string]): 1~3 个具体关键词（技能英文名、系统名、数值项），多个关键词会合并打分；不要把用户的整句问题当关键词传入
    """
    resolved_id, candidates = resolve_doc_id(doc_id)
    if resolved_id is None:
        if candidates:
            return ToolOutput(
                text=(
                    f"未能找到 doc_id='{doc_id}'，相近的有：{'、'.join(candidates)}。"
                    "请原样复制 id（大小写、下划线/连字符都不能改）"
                )
            )
        return ToolOutput(
            text=f"未能找到 doc_id='{doc_id}'。请先用 read_knowledge_sub_catalog 取准确 id"
        )

    # 归一化纠正要告诉模型，但它是**额外**字符：预算里先扣掉，别让它把输出顶过上限
    prefix = (
        f"（doc_id '{doc_id}' 已按 '{resolved_id}' 处理）\n---\n"
        if doc_id != resolved_id
        else ""
    )
    budget = None if max_chars is None else max(0, max_chars - len(prefix))

    chunks = retrieve_chunks_in_doc(retrieval_texts, resolved_id, max_chars=budget)

    if chunks:
        # chunk_ids 走 structured：只给观测/评测用，不进 text
        # （片段头里只有文档 title、没有 id，正文反解析不出来）
        text, injected_chunks = build_knowledge_block(chunks, max_chars=budget)
        return ToolOutput(
            text=prefix + text,
            structured={"chunk_ids": [c.chunk_id for c in injected_chunks]},
        )

    # id 是对的，只是关键词没命中 —— 这句必须和"id 找不到"区分开，
    # 否则模型会以为 id 错了，转头去翻目录白跑一轮。
    return ToolOutput(
        text=(
            f"《{resolved_id}》里没有命中这些关键词（{retrieval_texts}）。"
            "换更具体的技能名/系统名再试，或先用 search_knowledge 确认原文用词。"
        )
    )


@dispatcher.register
def retrieval_among_document(
    doc_ids: list[str],
    retrieval_text: str,
    max_chars: int | None = settings.max_chars_per_tool_call,
) -> ToolOutput:
    """在多个指定文档中，按**一个**关键词检回相关原文片段（用于跨文档横向比较）。

    何时用：需要在 2 篇以上文档之间对比同一主题时，例如比较两个职业的同类技能、
    或核对某条规则在多篇文档中的说法。
    何时不用：只查一篇文档（改用 retrieval_in_document，它支持多个关键词）。

    注意：本工具的参数形状与 retrieval_in_document **不同** ——
    这里是 doc_ids 数组 + retrieval_text **单个**关键词字符串。
    需要多个关键词时，请对本工具发起多次调用，每次传一个关键词。

    Args:
        doc_ids (list[string]): 目标文档 id 列表（2 篇以上），每个 id 都必须原样取自目录工具返回的条目 id
        retrieval_text (string): **一个**关键词字符串（技能英文名、系统名），不要传整句问题，也不要传数组
    """
    
    resolved_ids: dict[str, str] = {}
    invalid: dict[str, list[str]] = {}
    for raw_id in doc_ids:
        resolved_id, candidates = resolve_doc_id(raw_id)
        if resolved_id is None:
            invalid[raw_id] = candidates
        else:
            resolved_ids[raw_id] = resolved_id

    def invalid_text() -> str:
        parts = []
        for bad_id, candidates in invalid.items():
            if candidates:
                parts.append(
                    f"未能找到 doc_id='{bad_id}'，相近的有：{'、'.join(candidates)}。"
                    "请原样复制 id（大小写、下划线/连字符都不能改）"
                )
            else:
                parts.append(
                    f"未能找到 doc_id='{bad_id}'。"
                    "请先用 read_knowledge_sub_catalog 取准确 id"
                )
        return "\n".join(parts)

    # 一个 id 写错不该让整次调用失败：有效的照常查，无效的在末尾列出候选
    if not resolved_ids:
        return ToolOutput(text=invalid_text() or "没有可检索的 doc_id")

    notes = [
        f"（doc_id '{raw}' 已按 '{real}' 处理）"
        for raw, real in resolved_ids.items()
        if raw != real
    ]
    prefix = ("\n".join(notes) + "\n---\n") if notes else ""
    suffix = invalid_text()
    overhead = len(prefix) + (len(suffix) + len("\n---\n") if suffix else 0)
    budget = None if max_chars is None else max(0, max_chars - overhead)

    valid_ids = list(dict.fromkeys(resolved_ids.values()))
    chunks = retrieve_chunks(retrieval_text, valid_ids, max_chars=budget)

    if chunks:
        text, injected_chunks = build_knowledge_block(chunks, max_chars=budget)
        full = prefix + text + (("\n---\n" + suffix) if suffix else "")
        return ToolOutput(
            text=full,
            structured={"chunk_ids": [c.chunk_id for c in injected_chunks]},
        )

    tail = f"这些文档里没有命中关键词 {retrieval_text!r}，换更具体的名字再试。"
    return ToolOutput(text=((suffix + "\n" + tail) if suffix else tail))


@dispatcher.register
def search_knowledge(query: str) -> ToolOutput:
    """在整个知识库里按关键词定位片段，返回命中的文档与最相关原文（一步定位）。

    何时用：你手上有一个**具体的名字**（技能英文名、系统名、补丁条目名、数值项），
    但**不确定它属于哪篇文档**时。典型场景是从某篇文档里读到一个名词，
    需要反查"这个词出自哪一篇、原文怎么写的"。
    何时不用：
    - 已经知道确切的 doc_id → 用 retrieval_in_document（更省、更准）；
    - 只有一个模糊主题、连该查哪一类都不确定 → 先用 read_knowledge_catalog；
    - 要在 2 篇已知文档之间对比同一主题 → 用 retrieval_among_document。

    能力边界：它优先**覆盖更多文档**，每篇只取最相关的 1~3 段。
    因此它擅长"定位到是哪一篇"，不保证一次给全所有数值。
    片段头部带有 doc_id：需要该篇的更多细节时，用那个 doc_id 调 retrieval_in_document 深取。
    如果片段里没有你要的那个具体技能名/数值，就用 doc_id 深取 —— 不要换一段描述再搜一次。

    Args:
        query (string): **一个**具体名字（技能英文名 / 系统名 / 补丁条目名），1~3 个词。
            不要传用户的整句问题或疑问句，也不要一次塞多个不相关的名字 ——
            要查多个名字请分多次调用。
    """
    chunks = search_chunks(
        [query],
        top_n_docs=settings.chunk_search_top_n_docs,
        top_k_chunks=settings.chunk_search_per_doc,
        max_chars=settings.max_chars_per_tool_call,
    )

    if chunks:
        text, injected_chunks = build_knowledge_block(
            chunks=chunks, with_doc_id=True, max_chars=settings.max_chars_per_tool_call
        )
        return ToolOutput(
            text=text,
            structured={"chunk_ids": [c.chunk_id for c in injected_chunks]},
        )
    return ToolOutput(text="未能找到文档片段")
