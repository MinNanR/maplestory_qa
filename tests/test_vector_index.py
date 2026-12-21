import numpy as np

from backend.knowledge.chunker import KnowledgeChunk
from backend.knowledge.embedding import EmbeddingProvider
from backend.knowledge.vector_index import VectorIndex
import random
import string
from backend.knowledge.embedding import _l2_normalize

def _sample_chunks() -> list[KnowledgeChunk]:
    return [
        KnowledgeChunk(
            doc_id="skill_bishop",
            title="主教",
            heading_path="技能",
            seq=0,
            text="bishop revive skill",
        ),
        KnowledgeChunk(
            doc_id="kalos",
            title="卡洛斯",
            heading_path="机制",
            seq=0,
            text="kalos laser breath",
        ),
        KnowledgeChunk(
            doc_id="seren",
            title="塞伦",
            heading_path="机制",
            seq=0,
            text="seren dawn phase",
        ),
    ]


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name: str, dim: int = 4):
        self._model_name = model_name
        self._dim = max(dim, 4)
        self._passage_calls : list[list[str]] = []

    @property
    def model_id(self):
        return f"fake-embedding-provider/{self._model_name}"

    def _embed(self, t: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        if "bishop" in t:
            vec[0] = 1
        elif "kalos" in t:
            vec[1] = 1
        elif "seren" in t:
            vec[2] = 1
        else:
            vec[3] = 1
        return vec

    def embed_passage(self, texts: list[str]) -> np.ndarray:
        vecs = [self._embed(t) for t in texts]
        matrix = np.asarray(vecs, dtype=np.float32)
        self._passage_calls.append(texts)
        return _l2_normalize(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("query text must not be empty")

        embed = self._embed(text)
        vec = np.asarray(embed, dtype=np.float32)
        return _l2_normalize(vec)

def rand_string() -> str:
    chars = string.ascii_lowercase + string.digits
    return "".join(random.choices(chars, k=12))

def test_vector_index_lifecycle(tmp_path):
    cache_dir = tmp_path
    
    model_name1=  rand_string()
    model_name2 = rand_string()
    vi1 = VectorIndex(FakeEmbeddingProvider(model_name=model_name1), cache_dir=cache_dir)

    chunks = _sample_chunks()
    # 1. 冷启动构建 + 热启动 0 次重算
    stats1 = vi1.build_or_load(chunks=chunks)
    assert (
        stats1.computed == len(chunks) and stats1.reused == 0 and not stats1.cache_hit
    )

    vi2 = VectorIndex(FakeEmbeddingProvider(model_name=model_name1), cache_dir=cache_dir)
    stats2 = vi2.build_or_load(chunks=chunks)
    assert stats2.computed == 0 and stats2.reused == len(chunks) and stats2.cache_hit

    #2. 增量更新（改 1 条 + 增 1 条）：
    chunks[0].text = chunks[0].text + " modified"
    chunks.append(
        KnowledgeChunk(
            doc_id="kalos",
            title="卡洛斯",
            heading_path="机制",
            seq=0,
            text="kalos mechan",
        )
    )
    stats = vi1.build_or_load(chunks=chunks)
    assert stats.computed == 2 and stats.reused == 2
    
    #3. 模型切换缓存隔离
    vi = VectorIndex(FakeEmbeddingProvider(model_name=model_name2, dim=8), cache_dir=cache_dir)
    chunks = _sample_chunks()
    stats = vi.build_or_load(chunks=chunks)
    assert (
        stats.computed == len(chunks) and stats.reused == 0 and not stats.cache_hit
    )
    
    #4. 检索排序 + doc_ids 范围过滤 + 空边界：
    search_result = vi.search(query="bishop", top_k=1)
    assert len(search_result) == 1 and search_result[0][1] == 1
    
    search_result = vi.search(query="kalos", doc_ids=["kalos"])
    assert len(search_result) == 1 and search_result[0][0] == "kalos#0"
    
    assert len(vi.search(query="")) == 0
    assert len(vi.search(query="kalos", top_k=0)) == 0
    vi.build_or_load([])
    assert len(vi.search(query="kalos")) == 0
    
    #5 脏缓存自动恢复
    provider = FakeEmbeddingProvider(model_name="model1", dim=4)
    index1 = VectorIndex(provider=provider, cache_dir=cache_dir)
    manifest_path = index1._model_cache_dir() / "manifest.json"
    
    index1.build_or_load(chunks=chunks)
    manifest_path.write_text("{broken json", encoding="utf-8")
    
    index2 = VectorIndex(provider=provider, cache_dir=cache_dir)
    stats = index2.build_or_load(chunks=chunks)
    assert (
        stats.computed == len(chunks) and stats.reused == 0 and not stats.cache_hit
    )
    
    assert len(index2.search(query="bishop", top_k=1)) == 1
    
    index3 = VectorIndex(provider=provider, cache_dir=cache_dir)
    stats = index3.build_or_load(chunks=chunks)
    assert stats.computed == 0 and stats.reused == len(chunks) and stats.cache_hit
    
    #6. L2 零向量防 NaN：
    e = _l2_normalize(np.zeros((2,4), dtype=np.float32))    
    assert not np.isnan(e).any()

    print("all ok")

