from abc import ABC, abstractmethod
import math
from fastembed.rerank.cross_encoder import TextCrossEncoder
import httpx
from backend.config import settings


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


class RerankerProvider(ABC):

    @property
    @abstractmethod
    def model_id(self) -> str:
        """model id"""

    @abstractmethod
    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        """输入单条 query 与候选文本列表 documents，返回按 (-score, original_index) 降序排列的 [(原列表下标, 归一化分数), ...]"""
        """（若传了 top_n 则截断前 top_n 条）"""


class FastEmbedRerankerProvider(RerankerProvider):

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3-int8",
        batch_size: int = 32,
        max_chars: int = 1500,
    ):
        self._model_name = model_name
        self._model = None
        self._batch_size = batch_size
        self._max_chars = max_chars

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    @property
    def model_id(self):
        return f"fastembedreranker:{self._model_name}"

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        if (
            not (query or "").strip()
            or not documents
            or (top_n is not None and top_n <= 0)
        ):
            return []

        model = self._get_model()

        docs = [
            (
                d[: self._max_chars]
                if self._max_chars is not None and self._max_chars > 0
                else d
            )
            for d in documents
        ]
        raw_logits = list(
            model.rerank(query=query, documents=docs, batch_size=self._batch_size)
        )

        scores = [(i, _sigmoid(float(score))) for i, score in enumerate(raw_logits)]
        scores.sort(key=lambda kv: (-kv[1], kv[0]))
        return scores[:top_n]


class ApiRerankerProvider(RerankerProvider):

    def __init__(
        self,
        model_name,
        api_key,
        base_url,
        batch_size: int = 32,
        client: httpx.Client | None = None,
        max_chars: int = 1500,
    ):
        self._model_name = model_name
        self._batch_size = batch_size
        self._base_url = base_url
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=10.0)
        self._max_chars = max_chars

    @property
    def model_id(self):
        return f"apireranker:{self._model_name}"

    def rerank(self, query, documents, top_n=None):
        if (
            not (query or "").strip()
            or not documents
            or (top_n is not None and top_n <= 0)
        ):
            return []

        headers = {"Authorization": f"Bearer {self._api_key}"}

        docs = [
            (
                d[: self._max_chars]
                if self._max_chars is not None and self._max_chars > 0
                else d
            )
            for d in documents
        ]
        payload = {
            "model": self._model_name,
            "query": query,
            "documents": docs,
        }
        if top_n is not None:
            payload["top_n"] = top_n

        resp = self._client.post(url=self._base_url, headers=headers, json=payload)
        resp.raise_for_status()

        data = resp.json()

        results = data.get("results", [])

        scores = [
            (int(item["index"]), float(item["relevance_score"])) for item in results
        ]
        scores.sort(key=lambda kv: (-kv[1], kv[0]))
        return scores[:top_n]


def create_reranker_provider(max_chars = settings.rerank_max_chars):
    if settings.rerank_provider == "fastembed":
        return FastEmbedRerankerProvider(
            model_name=settings.rerank_model, batch_size=settings.rerank_batch_size, max_chars=max_chars
        )
    elif settings.rerank_provider == "api":
        if not (settings.rerank_api_base_url or "").strip():
            raise ValueError("invalidate rerank bae _url")
        if not (settings.rerank_api_key or "").strip():
            raise ValueError("invalidate rerank api key")
        return ApiRerankerProvider(
            model_name=settings.rerank_model,
            api_key=settings.rerank_api_key,
            base_url=settings.rerank_api_base_url,
            batch_size=settings.rerank_batch_size,
            max_chars=max_chars
        )

    raise ValueError("invalidate rerank provider")
