from abc import ABC, abstractmethod

import fastembed
import openai
import numpy as np

from backend.config import settings

e5_model_name = set(["intfloat/multilingual-e5-large"])


class EmbeddingProvider(ABC):

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Provider Id"""

    @abstractmethod
    def embed_passage(self, texts: list[str]) -> np.ndarray:
        """向量化文本片段，返回shape(len(texts), dim), dtype=float32,每行L2归一化"""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """编码单条查询。返回 shape=(dim,), dtype=float32, L2 归一化"""


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2安全归一化"""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class FastEmbedProvider(EmbeddingProvider):

    def __init__(
        self,
        model_name: str = "jinaai/jina-embeddings-v2-base-zh",
        batch_size: int = 64,
    ):
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None

    def _get_model(self) -> fastembed.TextEmbedding:
        if self._model is None:
            self._model = fastembed.TextEmbedding(model_name=self._model_name)
        return self._model

    @property
    def model_id(self):
        return f"fastembed:{self._model_name}"

    def embed_passage(self, texts: list[str]):
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        if self._model_name in e5_model_name:
            texts = [f"passage: {t}" for t in texts]
        embed = model.passage_embed(texts=texts, batch_size=self._batch_size)
        vecs = list(embed)
        arr = np.asarray(vecs, dtype=np.float32)
        return _l2_normalize(arr)

    def embed_query(self, text: str):
        if not text or not text.strip():
            raise ValueError("query text must not be empty")
        if self._model_name in e5_model_name:
            text = f"query: {text}"

        model = self._get_model()
        embed = next(model.query_embed([text]))
        vec = np.asarray(embed, dtype=np.float32)
        assert vec.ndim == 1
        return _l2_normalize(vec)


class OpenAICompatEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model_name, api_key, base_url, batch_size):
        self._client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self._model_name = model_name
        self._batch_size = batch_size

    @property
    def model_id(self):
        return f"openai:{self._model_name}"

    def embed_passage(self, texts: list[str]):
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self._model_name in e5_model_name:
            texts = [f"passage: {t}" for t in texts]
        else:
            texts = [t if t.strip() else "." for t in texts]

        all_vecs : list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            resp = self._client.embeddings.create(model=self._model_name, input=batch)
            items = sorted(resp.data, key=lambda x: x.index)
            if not len(items) == len(batch):
                raise RuntimeError("embed_passage error")
            all_vecs.extend(item.embedding for item in items)

        arr = np.asarray(all_vecs, dtype=np.float32)
        return _l2_normalize(arr)

    def embed_query(self, text):
        if not text or not text.strip():
            raise ValueError("query text must not be empty")
        if self._model_name in e5_model_name:
            text = f"query: {text}"
        else:
            text = text if text.strip() else "."

        resp = self._client.embeddings.create(model=self._model_name, input=[text])
        embedding = resp.data[0].embedding
        arr = np.asarray(embedding, dtype=np.float32)
        return _l2_normalize(arr)


def create_embedding_provider():
    if settings.embedding_provider == "fastembed":
        return FastEmbedProvider(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
        )
    elif settings.embedding_provider == "openai":
        if not (settings.embedding_api_key or "").strip():
            raise ValueError("invalidate embedding api key")
        if not (settings.embedding_api_base_url or "").strip():
            raise ValueError("invalidate embedding api base url")
        return OpenAICompatEmbeddingProvider(
            model_name=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_api_base_url,
            batch_size=settings.embedding_batch_size,
        )

    raise ValueError("invalidate embedding provider")


