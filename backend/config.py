from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Maplestory Knowledge Agent"
    llm_provider: str = "deepseek"
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str
    llm_model: str = "deepseek-flash"
    top_k: int = 10
    max_tool_rounds: int = 8
    # 单个工具调用字符上限。
    # W5 试过 6000→6400 来抵消"片段头加 doc_id#序号"的长度增长：结果是 74/251 次调用
    # **多**注入片段（原 6000 已是紧约束），行为漂移比"少注入末位一段"更大。
    # 故保持 6000，只接受 11/251（4.4%）调用丢末位片段，并在迭代文档里逐条核对
    # "丢掉的片段是否与该轮断言相关"（见 docs/iterations/010）。
    max_chars_per_tool_call: int = 6000
    max_tool_chars: int = 60_000  # 单轮工具调用总字符上限
    max_tool_chars_projection: int = 100_000  # 投影后工具调用总字符上限
    max_prompt_chars: int = 102_400  # 投影后正文总预算（硬上限）
    max_wall_s: int = 180  # 有效工具时间 = max_wall_s − 15（收口保留）
    tool_timeout_s: int = 20
    answer_turns_projection: int = 6
    fold_old_tool_messages: bool = True #折叠开关
    fold_tool_min_chars: int = 500 #低于改长度的工具不折叠
    fold_keep_recent_groups: int = 1 #最近几组完全不折叠

    # 知识库检索与注入相关配置
    knowledge_dir: str = "knowledge"  # 知识库根目录（相对仓库根）
    retrieval_top_docs: int = 15  # 意图解析阶段给 LLM 的候选知识条目数
    chunk_top_k: int = 6  # 每个命中文档单次检索最多取的片段数
    chunk_min_chars: int = 300  # 分块最小字符数（过小片段会合并）
    chunk_max_chars: int = 2500  # 分块最大字符数（超大块按段落硬切）
    knowledge_max_chars: int = 6000  # 单轮注入知识片段的总预算（字符）
    knowledge_pool_max_docs: int = 6  # 会话知识池最多同时保留的文档数（超出淘汰最旧）
    chunk_search_top_n_docs: int = 6  # 检索阶段最多命中的文档数（用于计算 chunk_top_k）
    chunk_search_per_doc: int = (
        3  # 检索阶段每个文档最多命中的片段数（用于计算 chunk_top_k）
    )
    heading_alpha: float = 3.0  # 检索时标题的权重

    # token 采集与成本核算
    # 流式响应默认不带,True时为每个块都携带用量统计，False时只在最后一个块提供用量统计
    # 届时 client 会自动降级重试一次（那一次调用就没有 usage）。
    llm_stream_include_usage: bool = True
    # 每百万 token 单价。None = 未知：成本指标显示为不可用，而不是 0。
    # 只存 token、不把金额写进 span —— 价格变了可以按新价重算历史数据。
    llm_price_input_per_mtok: float | None = None
    llm_price_output_per_mtok: float | None = None
    llm_price_cached_per_mtok: float | None = None

    # 向量编码相关
    embedding_provider: Literal["fastembed", "openai"] = "fastembed"
    embedding_model: str = "jinaai/jina-embeddings-v2-base-zh"
    embedding_api_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_batch_size: int = 64
    vector_cache_dir: str = ".cache/vector_index"

    # 混合检索与黑话扩展
    retrieval_mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    rrf_k: int = 60
    rrf_bm25_weight: float = 1.0
    rrf_vector_weight: float = 1.0
    hybrid_candidate_k: int = 40  # RRF 融合前每路取多少候选
    glossary_enabled: bool = True

    # 重排相关
    rerank_enable: bool = True
    rerank_top_n: int = 20
    rerank_max_chars: int = 1500
    rerank_provider: Literal["fastembed", "api"] = "fastembed"
    rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rerank_api_base_url: str | None = None
    rerank_api_key: str | None = None
    rerank_batch_size: int = 64


settings = Settings()
