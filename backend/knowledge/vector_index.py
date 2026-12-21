from dataclasses import dataclass
import hashlib
from pathlib import Path

from backend.knowledge.chunker import KnowledgeChunk
from backend.knowledge.embedding import EmbeddingProvider
import numpy as np
import json


@dataclass
class IndexBuildStats:
    total: int
    reused: int
    computed: int
    cache_hit: bool


class VectorIndex:

    def __init__(self, provider: EmbeddingProvider, cache_dir: Path | str):
        self._provider = provider
        self._cache_dir = Path(cache_dir)
        self._chunk_ids: list[str] = []
        self._doc_ids: list[str] = []
        self._matrix = np.empty((0, 0), dtype=np.float32)
        self._dim = 0

    def _load_cache(self) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
        model_id = self._provider.model_id
        model_dir = self._model_cache_dir()

        if not model_dir.exists():
            return {}, []

        try:
            manifest = json.loads(
                (model_dir / "manifest.json").read_text(encoding="utf-8")
            )
            vectors = np.load(model_dir / "vectors.npy")
            entry_array = manifest.get("entries", [])
            old_entries = [(e["chunk_id"], e["hash"]) for e in entry_array]
        except Exception:
            return {}, []

        if not (
            manifest.get("model_id") == model_id
            and vectors.ndim == 2
            and len(old_entries) == vectors.shape[0]
            and manifest.get("dim") == vectors.shape[1]
        ):
            return {}, []

        old_by_hash: dict[str, np.ndarray] = {}
        for i, (_, h) in enumerate(old_entries):
            old_by_hash[h] = vectors[i]

        return old_by_hash, old_entries

    def _model_cache_dir(self) -> Path:
        model_hash = hashlib.sha256(
            self._provider.model_id.encode("utf-8")
        ).hexdigest()[:16]
        return self._cache_dir / model_hash

    def _save_cache(self, chunk_ids: list[str], hashes: list[str], matrix: np.ndarray):
        model_dir = self._model_cache_dir()
        model_dir.mkdir(parents=True, exist_ok=True)

        vec_path = model_dir / "vectors.npy"
        tmp_vec: Path = model_dir / "vectors_tmp.npy"
        with open(tmp_vec, "wb") as f:
            np.save(f, matrix)
        tmp_vec.replace(vec_path)

        manifest = {
            "model_id": self._provider.model_id,
            "dim": self._dim,
            "entries": [
                {"chunk_id": chunk_id, "hash": hash}
                for chunk_id, hash in zip(chunk_ids, hashes)
            ],
        }

        manifest_path = model_dir / "manifest.json"
        tmp_manifest = model_dir / "manifest_tmp.json"
        with open(tmp_manifest, "w", encoding="utf-8") as f:
            manifest_json = json.dumps(manifest)
            f.write(manifest_json)
        tmp_manifest.replace(manifest_path)

    def build_or_load(self, chunks: list[KnowledgeChunk]) -> IndexBuildStats:
        if not chunks:
            self._chunk_ids = []
            self._doc_ids = []
            self._matrix = np.empty((0, 0), dtype=np.float32)
            self._dim = 0
            return IndexBuildStats(0, 0, 0, False)

        chunk_ids = [c.chunk_id for c in chunks]
        doc_ids = [c.doc_id for c in chunks]
        embed_texts = [_build_embed_text(c) for c in chunks]
        hashes = [_text_hash(t) for t in embed_texts]

        old_by_hash, old_entries = self._load_cache()

        rows: list[np.ndarray | None] = [None] * len(chunks)
        missing_indices = []
        missing_texts = []

        for i, (h, text) in enumerate(zip(hashes, embed_texts)):
            if h in old_by_hash:
                rows[i] = old_by_hash[h]
            else:
                missing_indices.append(i)
                missing_texts.append(text)

        if missing_texts:
            new_vecs = self._provider.embed_passage(missing_texts)
            for idx, vec in zip(missing_indices, new_vecs):
                rows[idx] = vec

        dim_check_flag = True
        if len(old_by_hash) > 0 and len(missing_texts) > 0:
            dim = len(rows[0])
            for remain in rows[1:]:
                if len(remain) != dim:
                    dim_check_flag = False
                    break
            if not dim_check_flag:
                rows = self._provider.embed_passage(embed_texts)

        matrix = np.vstack(rows).astype(np.float32)

        self._chunk_ids = chunk_ids
        self._doc_ids = doc_ids
        self._matrix = matrix
        self._dim = int(matrix.shape[1])

        cur_entries = list(zip(chunk_ids, hashes))
        if old_entries != cur_entries or not dim_check_flag:
            self._save_cache(chunk_ids, hashes, matrix)

        if dim_check_flag:
            return IndexBuildStats(
                total=len(matrix),
                reused=len(chunks) - len(missing_texts),
                computed=len(missing_texts),
                cache_hit=(len(missing_texts) == 0),
            )
        else:
            return IndexBuildStats(
                total=len(matrix), reused=0, computed=len(chunks), cache_hit=False
            )

    def search(self, query: str, top_k: int = 10, doc_ids: list[str] = None):
        if not (query or "").strip() or top_k <= 0 or self._matrix.size == 0:
            return []

        q_vec = self._provider.embed_query(query)
        assert q_vec.shape == (self._dim,)

        scores = self._matrix @ q_vec

        if doc_ids is not None:
            doc_id_set = set(doc_ids)
            if not doc_id_set:
                return []
            candidates = [
                (self._chunk_ids[i], float(scores[i]))
                for i, doc_id in enumerate(self._doc_ids)
                if doc_id in doc_id_set
            ]
        else:
            candidates = [
                (self._chunk_ids[i], float(scores[i]))
                for i in range(len(self._chunk_ids))
            ]

        candidates.sort(key=lambda kv: (-kv[1], kv[0]))
        return candidates[:top_k]


def _build_embed_text(chunk: KnowledgeChunk) -> str:
    return f"{chunk.title}\n{chunk.text}"


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    from backend.knowledge.knowledge import KNOWLEDGE_CATALOG, get_knowledge
    from backend.knowledge.chunker import split_document
    from backend.config import settings
    from backend.knowledge.embedding import create_embedding_provider
    import time

    all_chunks = []
    sorted(KNOWLEDGE_CATALOG)
    for doc_id, doc_info in KNOWLEDGE_CATALOG.items():
        doc_content = get_knowledge(doc_id)

        chunks = split_document(
            doc_content,
            doc_id=doc_id,
            title=doc_info["title"],
            min_chars=settings.chunk_min_chars,
            max_chars=settings.chunk_max_chars,
        )

        all_chunks.extend(chunks)

    chunk_map = {c.chunk_id: c for c in all_chunks}
    
    provider = create_embedding_provider()
    index1 = VectorIndex(provider=provider, cache_dir=settings.vector_cache_dir)
    
    start = time.perf_counter()
    stats = index1.build_or_load(all_chunks)
    time_use = (time.perf_counter() - start) * 1000
    print(stats)
    print(f"耗时: {time_use}")
    
    
    # print("-" * 10)
    # index2 = VectorIndex(provider=provider, cache_dir=settings.vector_cache_dir)
    # start = time.perf_counter()
    # stats = index2.build_or_load(all_chunks)
    # time_use = (time.perf_counter() - start) * 1000 
    # print(stats)
    # print(f"耗时: {time_use}")
    
    # def print_search_result(sr):
    #     for chunk_id, score in sr:
    #         print(f"chunk_id:{chunk_id},score={score}")        
        
    # print("-" * 8)
    # print_search_result(index1.search("主教复活队友的技能冷却多久"))
    # print("-" * 8)
    # print_search_result(index1.search("攻击血量最高敌人叠层加无视"))
    # print("-" * 8)
    # print_search_result(index2.search("卡洛斯嘴炮机制"))