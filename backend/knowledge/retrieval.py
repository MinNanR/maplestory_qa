"""
知识库本地检索（backend/knowledge/retrieval.py）

零外部依赖的 BM25-风格检索，服务于两处上下文瘦身：
1. retrieve_documents()：意图解析前，从目录条目（title/description/keyword）
   中筛出少量候选 knowledge_id，替代把整份 build_catalog() 塞进提示词；
2. retrieve_chunks()：回答前，在指定文档内按问题截取相关片段，
   替代把文档全文注入上下文；并保证「池内每个文档至少返回其最高分片段」，
   从而让多轮对话中历史轮次解析出的知识（如塞伦机制）在后续追问中仍然在场。

索引为模块级缓存，以知识库文件 mtime 指纹判断变更后自动重建
（新增/修改知识文档后无需重启，下一次调用即生效）。

用法：
    python -m backend.knowledge.retrieval --query "虎影 Bravado 技能效果"
    python -m backend.knowledge.retrieval --query "卡洛斯 Chaos 入场条件" --id kalos

对外 API：
    tokenize(text)
    retrieve_documents(query, top_n=None, min_score=0.0)
    retrieve_chunks(query, doc_ids, top_k=None, max_chars=None)
    filter_valid_ids(ids)
    doc_chars(doc_id)
    format_candidates(ids, max_chars=3000)
    build_knowledge_block(chunks)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import re
from difflib import get_close_matches
from typing import Literal

from backend.config import settings
from backend.knowledge.chunker import KnowledgeChunk, split_document
from backend.knowledge.knowledge import (
    DEFAULT_KNOWLEDGE_DIR,
    KNOWLEDGE_CATALOG,
    get_knowledge,
    parse_meta_file,
)
from backend.knowledge.reranker import RerankerProvider, create_reranker_provider
from backend.knowledge.vector_index import VectorIndex
from backend.knowledge.embedding import create_embedding_provider
from backend.knowledge.glossary import expand_query
from backend.knowledge.hybrid import rrf_fuse

import logging

from backend.observability.trace import (
    KIND_RETRIEVAL,
    TurnTrace,
    get_current_trace_context,
    span_timer,
)

logger = logging.getLogger(__name__)

# 词元化：ASCII 字母数字整段为词元；CJK 单字为词元（配合 meta 关键词/同义词使用）
_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """单字 + 相邻双字（bigram）混合分词

    CJK 连续片段内同时产出 unigram 与 bigram，ASCII 仍按整词：
        "强化核心" → 强 化 核 心 强化 化核 核心
    保留 unigram 是兜底：bigram 要求两字连续，单字至少还能召回；
    纯 bigram 会让"只命中一个字"的查询彻底落空。
    """
    text = (text or "").lower()
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if "\u4e00" <= ch <= "\u9fff":
            # 收集连续 CJK 片段：bigram 只在片段内生成，不跨标点/空格
            j = i
            while j < n and "\u4e00" <= text[j] <= "\u9fff":
                j += 1
            seg = text[i:j]
            out.extend(seg)  # unigram
            out.extend(seg[k : k + 2] for k in range(len(seg) - 1))  # bigram
            i = j
        else:
            m = _WORD_RE.match(text, i)
            if m:
                out.append(m.group())
                i = m.end()
            else:
                i += 1
    return out


class Bm25Index:
    """极简 BM25（k1≈1.5, b≈0.75），基于倒排表实现，纯标准库。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[str, int]] = {}  # 词元 -> {doc_id: tf}
        self._doc_len: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self.n_docs = 0
        self.avgdl = 0.0

    def add_doc(self, doc_id: str, tokens: list[str]) -> None:
        if not tokens:
            return
        counts: dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        self._doc_len[doc_id] = len(tokens)
        for t, tf in counts.items():
            self._postings.setdefault(t, {})[doc_id] = tf
        self.n_docs += 1

    def build(self) -> None:
        n = self.n_docs
        self.avgdl = (sum(self._doc_len.values()) / n) if n else 0.0
        self._idf = {}
        for t, post in self._postings.items():
            df = len(post)
            self._idf[t] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: list[str]) -> list[tuple[str, float]]:
        """按分数降序返回 [(doc_id, score), ...]。"""
        if not query_tokens or self.n_docs == 0:
            return []
        acc: dict[str, float] = {}
        seen: set[str] = set()
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for t in query_tokens:
            if t in seen or t not in self._postings:
                continue
            seen.add(t)
            idf = self._idf.get(t, 0.0)
            for doc_id, tf in self._postings[t].items():
                dl = self._doc_len[doc_id]
                denom = tf + k1 * (1 - b + b * dl / avgdl) if avgdl else (tf + k1)
                acc[doc_id] = acc.get(doc_id, 0.0) + idf * (tf * (k1 + 1)) / denom
        return sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))


# ---------------------------------------------------------------------------
# 模块级索引缓存（文档索引 + 片段索引），按知识库 mtime 指纹懒重建
# ---------------------------------------------------------------------------

_DOC_INDEX: Bm25Index | None = None
_CHUNK_INDEX: Bm25Index | None = None
_CHUNKS: dict[str, KnowledgeChunk] = {}  # chunk_id -> chunk
_CHUNK_OF_DOC: dict[str, list[str]] = {}  # doc_id -> [按 seq 排序的 chunk_id]
_DOC_CHARS: dict[str, int] = {}  # doc_id -> 文档全部分块字符数
_FINGERPRINT: tuple[int, int] | None = None
_CHUNK_HEADING_TOKENS: dict[str, set[str]] = (
    {}
)  # chunk_id -> 该片段标题路径的词元集合（用于标题命中加成）

_VECTOR_INDEX: VectorIndex | None = None
_VECTOR_INDEX_FAILED: bool = False

_RERANKER: RerankerProvider | None = None
_RERANKER_FAILED: bool = False


def _fingerprint() -> tuple[int, int]:
    """知识库文件指纹：(文件数, 最新 mtime_ns)。"""
    kb_dir = DEFAULT_KNOWLEDGE_DIR
    if not kb_dir.is_dir():
        return (0, 0)
    count = 0
    last = 0
    for p in kb_dir.rglob("*.md"):
        count += 1
        try:
            last = max(last, p.stat().st_mtime_ns)
        except OSError:
            pass
    return (count, last)


def _ensure_indexes() -> None:
    global _DOC_INDEX, _CHUNK_INDEX, _CHUNKS, _CHUNK_OF_DOC, _DOC_CHARS, _FINGERPRINT, _CHUNK_HEADING_TOKENS, _VECTOR_INDEX, _VECTOR_INDEX_FAILED
    fp = _fingerprint()
    if fp == _FINGERPRINT and _DOC_INDEX is not None:
        return

    doc_index = Bm25Index()
    chunk_index = Bm25Index()
    chunks: dict[str, KnowledgeChunk] = {}
    chunk_of_doc: dict[str, list[str]] = {}
    doc_chars: dict[str, int] = {}
    chunk_heading_tokens: dict[str, set[str]] = {}

    for doc_id in sorted(KNOWLEDGE_CATALOG):
        info = KNOWLEDGE_CATALOG[doc_id]
        title = str(info.get("title") or doc_id)
        meta_parts = [
            str(info.get("description") or ""),
            str(info.get("keyword") or ""),
            " ".join(map(str, info.get("tags") or [])),
            str(info.get("folder") or ""),
        ]
        doc_index.add_doc(doc_id, tokenize(f"{title} {' '.join(meta_parts)}"))

        text = get_knowledge(doc_id)
        if not text:
            continue
        doc_chunks = split_document(
            text,
            doc_id,
            title,
            min_chars=settings.chunk_min_chars,
            max_chars=settings.chunk_max_chars,
        )
        ids: list[str] = []
        total = 0
        for c in doc_chunks:
            chunks[c.chunk_id] = c
            ids.append(c.chunk_id)
            total += len(c.text)
            chunk_index.add_doc(c.chunk_id, tokenize(c.text))
            chunk_heading_tokens[c.chunk_id] = set(tokenize(c.heading_path))
        chunk_of_doc[doc_id] = ids
        doc_chars[doc_id] = total

    doc_index.build()
    chunk_index.build()

    _DOC_INDEX = doc_index
    _CHUNK_INDEX = chunk_index
    _CHUNKS = chunks
    _CHUNK_OF_DOC = chunk_of_doc
    _DOC_CHARS = doc_chars
    _FINGERPRINT = fp
    _CHUNK_HEADING_TOKENS = chunk_heading_tokens
    _VECTOR_INDEX = None
    _VECTOR_INDEX_FAILED = False


def _resolve_vector_cache_dir() -> str:
    """按知识库目录自动隔离向量缓存，避免切换 KNOWLEDGE_DIR 时互相覆写。

    - 若显式配置了非默认 VECTOR_CACHE_DIR，直接使用用户配置；
    - 若使用默认 knowledge 目录，保持 .cache/vector_index 兼容既有缓存；
    - 若切换到其他目录（如 knowledge_ext），自动派生 .cache/vector_index_<目录名>。
    """
    cache_dir = settings.vector_cache_dir
    if cache_dir != ".cache/vector_index":
        return cache_dir
    if DEFAULT_KNOWLEDGE_DIR.name == "knowledge":
        return cache_dir
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", DEFAULT_KNOWLEDGE_DIR.name).strip("_") or "custom"
    return f"{cache_dir}_{safe_name}"


def _ensure_vector_indexes() -> VectorIndex | None:
    global _VECTOR_INDEX, _VECTOR_INDEX_FAILED
    if _VECTOR_INDEX_FAILED:
        return None
    if _VECTOR_INDEX is not None:
        return _VECTOR_INDEX

    try:
        embedding_provider = create_embedding_provider()
        vector_index = VectorIndex(
            provider=embedding_provider, cache_dir=_resolve_vector_cache_dir()
        )
        vector_index.build_or_load(list(_CHUNKS.values()))
    except Exception as e:
        _VECTOR_INDEX = None
        _VECTOR_INDEX_FAILED = True
        logger.warning("VectorIndex init failed, fallback to BM25: %s", e)
        return None

    _VECTOR_INDEX = vector_index
    return vector_index


def _ensure_reranker() -> RerankerProvider | None:
    global _RERANKER, _RERANKER_FAILED
    if _RERANKER_FAILED:
        return None
    if _RERANKER is not None:
        return _RERANKER

    try:
        reranker = create_reranker_provider(max_chars=settings.rerank_max_chars)
        _RERANKER_FAILED = False
    except Exception as e:
        _RERANKER = None
        _RERANKER_FAILED = True
        logger.warning("Reranker init failed : %s", e)
        return None

    _RERANKER = reranker
    return reranker


def _rank_chunks(q_tokens: list[str]) -> list[tuple[str, float]]:
    """_CHUNK_INDEX 的 BM25 分数 × 标题命中加成，按分数降序返回。

    加权的目的是**改顺序**，所以这里必须重新排序；`(-score, chunk_id)` 的
    tie-break 与 Bm25Index.score 保持一致，否则同分片段的顺序会随实现漂移。
    """
    if not q_tokens:
        return []
    heading_alpha = settings.heading_alpha
    q_set = set(q_tokens)
    token_len = len(q_set)
    scores: dict[str, float] = {}
    for cid, score in _CHUNK_INDEX.score(q_tokens):
        heading = _CHUNK_HEADING_TOKENS.get(cid)
        weight = len(q_set & heading) / token_len if heading else 0.0
        scores[cid] = score * (1.0 + heading_alpha * weight)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@contextmanager
def _retrieval_span(
    trace: TurnTrace | None, name: str, parent_span_id: str | None, step: int | None
):
    if trace is None:
        yield None
    else:
        span = trace.start_span(
            name=name, kind=KIND_RETRIEVAL, parent_span_id=parent_span_id, step=step
        )
        with span_timer(span):
            yield span


def _rank_chunks_hybrid(
    queries,
    *,
    doc_ids=None,
    mode=None,
    candidate_k: int | None = None,
    rerank: bool | None = None,
    trace: TurnTrace | None = None,
) -> list[tuple[str, float]]:
    queries = [q.strip() for q in (queries or []) if q and q.strip()]
    if not queries:
        return []

    effective_k = settings.hybrid_candidate_k if candidate_k is None else candidate_k
    if effective_k <= 0:
        return []
    mode = mode if mode else settings.retrieval_mode
    if mode not in ["bm25", "vector", "hybrid"]:
        raise ValueError("invalid query mode")

    def query_str(original_query: str):
        if settings.glossary_enabled:
            expanded_query, _ = expand_query(original_query)
            return expanded_query
        return original_query

    _ensure_indexes()
    rerank_enable = rerank if rerank is not None else settings.rerank_enable
    trace_context, parent_span_id, step = get_current_trace_context()
    trace = trace if trace is not None else trace_context

    bm25_ranked: list[tuple[str, float]] = []
    vector_ranked: list[tuple[str, float]] = []
    if mode in ["bm25", "hybrid"]:
        with _retrieval_span(
            trace, name="retrieval:bm25", parent_span_id=parent_span_id, step=step
        ) as span:
            q_tokens = []
            for query in queries:
                q_tokens.extend(tokenize(query_str(query)))
            bm25_ranked = _rank_chunks(q_tokens=q_tokens)
            if doc_ids is not None:
                doc_id_set = set(doc_ids)
                bm25_ranked = [
                    (cid, score)
                    for cid, score in bm25_ranked
                    if _CHUNKS[cid].doc_id in doc_id_set
                ]
            bm25_ranked = bm25_ranked[:effective_k]
            if span is not None:
                span.detail = {"candidate": len(bm25_ranked)}
            # span.detail = detail

    if mode in ["vector", "hybrid"]:
        vector_index = _ensure_vector_indexes()
        if vector_index is not None:
            with _retrieval_span(
                trace, name="retrieval:vector", parent_span_id=parent_span_id, step=step
            ) as span:
                raw_query = " ".join(query_str(q) for q in queries)
                vector_ranked = vector_index.search(
                    raw_query, top_k=effective_k, doc_ids=doc_ids
                )
                if span is not None:
                    span.detail = {"candidate": len(vector_ranked)}
                # span.detail = detail

    if mode == "bm25":
        stage1 = bm25_ranked
    elif mode == "vector":
        stage1 = vector_ranked
    else:
        with _retrieval_span(
            trace, name="retrieval:rrf", parent_span_id=parent_span_id, step=step
        ):
            stage1 = rrf_fuse(
                ranked_lists=[bm25_ranked, vector_ranked],
                weights=[settings.rrf_bm25_weight, settings.rrf_vector_weight],
                k=settings.rrf_k,
                top_k=effective_k,
            )

    if not rerank_enable or len(stage1) <= 1:
        return stage1

    reranker = _ensure_reranker()
    if reranker is None:
        logger.warning("reranker is unavailable, fall back to original result")
        return stage1

    candidates = stage1[: settings.rerank_top_n]
    docs = [f"{_CHUNKS[cid].title}\n{_CHUNKS[cid].text}" for cid, _ in candidates]
    rerank_query = " ".join(query_str(q) for q in queries)

    with _retrieval_span(
        trace, name="retrieval:rerank", parent_span_id=parent_span_id, step=step
    ) as span:
        try:
            rerank_indices = reranker.rerank(
                query=rerank_query, documents=docs, top_n=settings.rerank_top_n
            )
            reranked = [
                (candidates[idx][0], score)
                for idx, score in rerank_indices
                if 0 <= idx < len(candidates)
            ]
            if span is not None:
                span.detail = {
                    "in_count": len(candidates),
                    "out_count": len(reranked),
                    "fallback": False,
                }
        except Exception as e:
            logger.warning(f"rerank error {e}")
            if span is not None:
                span.error = str(e)
                span.detail = {"in_count": len(candidates), "fallback": True}
            return stage1
    return reranked


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def filter_valid_ids(ids: list[str]) -> list[str]:
    """过滤掉目录中不存在的 id（LLM 可能输出幻觉 id），保序去重。"""
    seen: set[str] = set()
    valid: list[str] = []
    for i in ids or []:
        if i in KNOWLEDGE_CATALOG and i not in seen:
            seen.add(i)
            valid.append(i)
    return valid


def doc_chars(doc_id: str) -> int:
    """文档全部分块的总字符数（用于知识池预算/淘汰）。"""
    _ensure_indexes()
    return _DOC_CHARS.get(doc_id, 0)


def retrieve_documents(
    query: str,
    top_n: int | None = None,
    min_score: float = 0.0,
) -> list[tuple[str, float]]:
    """按问题从目录条目中检索候选知识条目，返回 [(knowledge_id, score), ...]。"""
    _ensure_indexes()
    if top_n is None:
        top_n = settings.retrieval_top_docs
    out: list[tuple[str, float]] = []
    for doc_id, score in _DOC_INDEX.score(tokenize(query)):
        if score < min_score:
            continue
        out.append((doc_id, score))
        if len(out) >= top_n:
            break
    return out


def retrieve_chunks(
    query: str,
    doc_ids: list[str],
    top_k: int | None = None,
    max_chars: int | None = None,
    mode: Literal["bm25", "vector", "hybrid"] | None = None,
) -> list[KnowledgeChunk]:
    """在给定文档内按问题截取片段，总量受 max_chars 预算约束。

    选择策略（关键：保证多轮知识在场）：
    1. 第一遍：每个传入文档至少返回其最高分片段（预算允许时），
       使历史轮次解析出的文档在后续追问中仍被注入；
    2. 第二遍：按相关分降序填充剩余预算（每文档最多 top_k 个片段）。

    **返回值必须和 retrieve_chunks_in_doc 一致：list[KnowledgeChunk]。**
    这里曾经返回 `(chunk, score)` 元组，而两个调用方（工具层、会话层）都按
    KnowledgeChunk 用、build_knowledge_block 也只认 KnowledgeChunk ——
    结果是 retrieval_among_document **每次调用都失败**。分数只在内部排序用，
    调用方不需要它，所以不要往外带。
    """
    _ensure_indexes()
    if top_k is None:
        top_k = settings.chunk_top_k
    if max_chars is None:
        max_chars = settings.knowledge_max_chars

    valid = [d for d in doc_ids if d in _CHUNK_OF_DOC]
    if not valid:
        return []

    # q_tokens = tokenize(query)
    # doc_score = dict(_DOC_INDEX.score(q_tokens))
    # chunk_score = dict(_rank_chunks(q_tokens))
    ranked = _rank_chunks_hybrid(queries=[query], doc_ids=valid, mode=mode)
    chunk_score = dict(ranked)

    doc_score: dict[str, float] = {}
    for cid, score in ranked:
        did = _CHUNKS[cid].doc_id
        if did not in doc_score:
            doc_score[did] = score

    def rank_ids(doc_id: str) -> list[str]:
        return sorted(
            _CHUNK_OF_DOC[doc_id],
            key=lambda cid: (-chunk_score.get(cid, 0.0), _CHUNKS[cid].seq),
        )

    # 相关度高的文档在前；同分时更新鲜（列表靠后）的优先，保证新知识不输给旧知识
    recency = {doc_id: i for i, doc_id in enumerate(valid)}
    doc_order = sorted(valid, key=lambda d: (-doc_score.get(d, 0.0), -recency[d]))

    selected: list[str] = []
    used_chars = 0

    def fits(chunk_id: str) -> bool:
        return used_chars + len(_CHUNKS[chunk_id].text) <= max_chars

    # 第一遍：每个文档至少一段
    for doc_id in doc_order:
        ids = rank_ids(doc_id)
        if ids and fits(ids[0]):
            selected.append(ids[0])
            used_chars += len(_CHUNKS[ids[0]].text)

    # 第二遍：填充剩余预算
    for doc_id in doc_order:
        for chunk_id in rank_ids(doc_id)[1:top_k]:
            if chunk_id in selected:
                continue
            if not fits(chunk_id):
                break
            selected.append(chunk_id)
            used_chars += len(_CHUNKS[chunk_id].text)

    # 这里不能写成 `chunk_score[cid]`：第一遍是"每个文档至少一段"的兜底，
    # 该片段可能对查询**零命中**（没有 score 条目），于是 [cid] 抛
    # KeyError（错误信息就是一串 chunk_id，看着完全不像检索的问题）。
    # 既然调用方不要分数，直接返回片段，这个坑连根去掉。
    return [_CHUNKS[cid] for cid in selected]


def retrieve_chunks_in_doc(
    queries: list[str],
    doc_id: str,
    top_k: int | None = None,
    max_chars: int | None = None,
    mode: Literal["bm25", "vector", "hybrid"] | None = None,
) -> list[KnowledgeChunk]:
    _ensure_indexes()
    if top_k is None:
        top_k = settings.chunk_top_k
    if max_chars is None:
        max_chars = settings.knowledge_max_chars

    if doc_id not in _CHUNK_OF_DOC:
        return []

    used_chars = 0

    # q_tokens = []
    # for query in queries:
    #     q_tokens.extend(tokenize(query))
    # chunk_score = dict(_rank_chunks(q_tokens))
    chunk_score = dict(
        _rank_chunks_hybrid(queries=queries, doc_ids=[doc_id], mode=mode)
    )

    def rank_ids(doc_id: str) -> list[str]:
        return sorted(
            _CHUNK_OF_DOC[doc_id],
            key=lambda cid: (-chunk_score.get(cid, 0.0), _CHUNKS[cid].seq),
        )

    def fits(chunk_id: str) -> bool:
        return used_chars + len(_CHUNKS[chunk_id].text) <= max_chars

    selected = []
    for chunk_id in rank_ids(doc_id)[:top_k]:
        if fits(chunk_id):
            chunk = _CHUNKS[chunk_id]
            selected.append(chunk)
            used_chars += len(chunk.text)

    return selected


def search_chunks(
    queries: list[str],
    *,
    top_n_docs: int | None = None,
    top_k_chunks: int | None = None,
    max_chars: int | None = None,
    min_score: float = 0.0,
    mode: Literal["bm25", "vector", "hybrid"] | None = None,
) -> list[KnowledgeChunk]:
    _ensure_indexes()
    if isinstance(queries, str):  # 单条字符串会被按字符拆开，静默查错
        queries = [queries]
    if max_chars is None:
        max_chars = settings.knowledge_max_chars
    if top_k_chunks is None:
        top_k_chunks = settings.chunk_top_k

    # q_tokens = []
    # for query in queries:
    #     q_tokens.extend(tokenize(query))

    # 全库片段降序。文档分 = 该文档最佳片段的分（降序里首次出现即最高），
    # 所以这里用片段索引反推，不需要再跑一遍 _DOC_INDEX。
    ranked = _rank_chunks_hybrid(queries=queries, mode=mode)
    chunk_score = dict(ranked)
    doc_score: dict[str, float] = {}
    for _cid, _score in ranked:
        _doc_id = _CHUNKS[_cid].doc_id
        if _doc_id not in doc_score:
            doc_score[_doc_id] = _score

    def rank_ids(doc_id: str) -> list[str]:
        return sorted(
            _CHUNK_OF_DOC[doc_id],
            key=lambda cid: (-chunk_score.get(cid, 0.0), _CHUNKS[cid].seq),
        )

    doc_ids = list(doc_score.keys())
    if top_n_docs is not None:
        doc_ids = doc_ids[:top_n_docs]

    doc_ids = [doc_id for doc_id in doc_ids if doc_score.get(doc_id, 0.0) >= min_score]

    selected: list[str] = []
    used_chars = 0

    def fits(chunk_id: str) -> bool:
        return used_chars + len(_CHUNKS[chunk_id].text) <= max_chars

    for doc_id in doc_ids:
        chunk_ids = rank_ids(doc_id)
        if chunk_ids and fits(chunk_ids[0]):
            selected.append(chunk_ids[0])
            used_chars += len(_CHUNKS[chunk_ids[0]].text)

    for doc_id in doc_ids:
        for chunk_id in rank_ids(doc_id)[1:top_k_chunks]:
            if chunk_id in selected:
                continue
            if chunk_score.get(chunk_id, 0.0) < min_score:
                continue
            if not fits(chunk_id):
                break
            selected.append(chunk_id)
            used_chars += len(_CHUNKS[chunk_id].text)

    return [_CHUNKS[cid] for cid in selected]


def format_candidates(ids: list[str], max_chars: int = 3000) -> str:
    """把候选知识条目压缩成一行一条的紧凑文本（供意图解析 LLM 选择）。"""
    lines: list[str] = []
    for doc_id in ids:
        info = KNOWLEDGE_CATALOG.get(doc_id)
        if not info:
            continue
        title = str(info.get("title") or doc_id)
        keyword = str(info.get("keyword") or "")
        description = str(info.get("description") or "")
        if len(keyword) > 90:
            keyword = keyword[:90] + "…"
        if len(description) > 60:
            description = description[:60] + "…"
        line = f"- id: {doc_id} | title: {title}"
        if keyword:
            line += f" | keyword: {keyword}"
        if description:
            line += f" | description: {description}"
        lines.append(line)
        if sum(len(l) + 1 for l in lines) > max_chars:
            lines = lines[: max(1, len(lines) - 1)]
            break
    return "\n".join(lines)


def build_knowledge_block(
    chunks: list[KnowledgeChunk], *, max_chars: int | None = None
) -> tuple[str, list[KnowledgeChunk]] | None:
    """把检索片段拼成注入用的知识块，返回 (文本, 实际注入的片段)；无片段返回 None。

    **预算按渲染后的长度算**（片段头 + 正文 + 分隔符），不是只算正文：
    片段头会随片段数线性叠加，只算正文会让输出超出名义预算
    （实测 138/269 次调用超 15%，最大 8070/6000）。

    `structured["chunk_ids"]` 必须取自返回的第二个值 —— 给模型看的、给评测记分的
    必须是同一批片段，否则会给"没进上下文"的片段记召回。

    片段头里带 `doc_id#序号`（= `chunk_id` 原样）：模型必须能**看见**才能引用。
    这不是"顺手多打几个字符"—— 之前 chunk_id 只走 structured、不进上下文，
    于是"答案标出处"在物理上做不到（W5 §0.1）。标题保留：它是模型判断
    "这篇讲什么"的线索，比 id 更像人话。
    """
    if not chunks:
        return None

    head = (
        "以下是按你的问题从知识库检索到的相关片段"
        "（片段可能不完整；若信息不足，请如实说明，不要编造）："
    )
    sep = "\n\n----\n\n"

    def render(i: int, n: int, c: KnowledgeChunk) -> str:
        # section = c.heading_path or c.title
        line = f"【片段 {i}/{n}｜doc_id: {c.chunk_id}" f"｜文档：{c.title}】"
        return f"{line}\n{c.text}"

    # 从尾部逐个丢弃，直到渲染长度落进预算；至少保留 1 段。
    # 段数变化会影响片段头的宽度，所以每次都按当前段数重渲染再比长度。
    chosen = list(chunks)
    while True:
        n = len(chosen)
        text = sep.join([head] + [render(i, n, c) for i, c in enumerate(chosen, 1)])
        if max_chars is None or len(text) <= max_chars or n <= 1:
            return text, chosen
        chosen.pop()


def build_sub_catalog(knowledge_dir: Path, max_chars: int | None = None) -> str:
    meta = parse_meta_file(knowledge_dir)
    ids = [e.id for e in meta.entries]
    if max_chars is None:
        from backend.config import settings

        max_chars = settings.knowledge_max_chars
    return format_candidates(ids=ids, max_chars=max_chars)


def get_chunk_text(chunk_id: str) -> str | None:
    """按 chunk_id 取片段文本；未收录时返回 None（不要抛异常）。

    评测侧会对 LLM 可能产出的幻觉 id 逐个调用，抛异常会连累整轮的采集。
    """
    _ensure_indexes()
    chunk = _CHUNKS.get(chunk_id)
    return chunk.text if chunk else None


def resolve_doc_id(doc_id: str) -> tuple[str | None, list[str]]:
    """把模型给的 doc_id 解析成目录里的真实 id，并给出相近候选。

    返回 (真实 id, []) 或 (None, 候选列表)。提示文案由调用方（工具层）负责。
    做四件事：**下划线/连字符归一**、**容忍误带上来的 `#片段号`**、
    **容忍漏掉结尾连字符**、**相近候选**。

    后两条是 W5 之后才需要的：
      - 片段头现在写成 `doc_id: seren#2`（模型必须看得见才引得出），于是它会
        把这个整串原样当作 `doc_id` 传回来（实测 `seren#2`、`skill_ark#101`、`kalos#3`）；
      - 真实 id 里有一批以连字符结尾（`skill_arch-mage-fire-poison-`），
        模型几乎总会漏掉那个结尾 `-`。
    这两类都会让检索返回空片段、白烧一轮预算（定版 run 里 8 次空调用中 5 次属此类）。
    """
    _ensure_indexes()  # 索引是懒建的：这里不先建，第一次调用会看到空字典

    # `seren#2` → `seren`：片段号是片段头的语法，不是 doc_id 的一部分。
    stem = doc_id.split("#", 1)[0].strip()

    for candidate_id in (doc_id, stem):
        # 顺序有讲究：**先试原串**，再试归一化后的。
        # 真实 id 里有一批本身带下划线（`skill_arch-mage-fire-poison-`），
        # 无条件 `_`→`-` 会把它改成 `skill-arch-mage-fire-poison-`，永远对不上。
        for raw in (candidate_id, candidate_id.replace("_", "-")):
            for form in (raw, f"{raw}-"):
                if form in _CHUNK_OF_DOC:
                    return form, []

    normalized = stem.replace("_", "-")
    candidates = [i for i in _CHUNK_OF_DOC if normalized in i][:3]
    if len(candidates) < 3:
        more = get_close_matches(
            normalized, list(_CHUNK_OF_DOC), 3 - len(candidates), cutoff=0.6
        )
        candidates.extend(c for c in more if c not in candidates)
    return None, candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="知识库本地检索演示")
    parser.add_argument("--query", default="虎影 Bravado 技能效果", help="检索问题")
    parser.add_argument("--top", type=int, default=None, help="候选条目数")
    parser.add_argument(
        "--id", action="append", default=None, help="限定检索的 knowledge_id（可多次）"
    )
    args = parser.parse_args()

    docs = retrieve_documents(args.query, top_n=args.top)
    print(f"问题：{args.query}")
    print(f"候选知识条目（{len(docs)} 个）：")
    for doc_id, score in docs:
        print(f"  - {doc_id} (score={score:.3f})")

    doc_ids = args.id if args.id else [doc_id for doc_id, _ in docs[:3]]
    chunks = retrieve_chunks(args.query, doc_ids)
    print(f"\n命中片段（{len(chunks)} 个，预算 {settings.knowledge_max_chars} 字符）：")
    for c in chunks:
        print(f"  - {c.chunk_id} | 章节：{c.heading_path or '无'} | {len(c.text)} 字符")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
