import asyncio
from decimal import Decimal

import pytest
from backend.knowledge import reranker
import httpx
import json
from backend.config import settings
from backend.knowledge.reranker import create_reranker_provider
from backend.knowledge import retrieval
from backend.observability.trace import KIND_TOOL, TurnTrace, bind_trace


class FakeEncoder:
    def __init__(self, max_chars: int | None = 1500):
        self._max_chars = max_chars

    def rerank(self, query, documents, batch_size=64, **kwargs):
        self._documents = documents
        return [-1.5, 2.0, 2.0, 2.0]


def test_fastembed_rerank_order_tiebreak_and_sigmoid(monkeypatch: pytest.MonkeyPatch):
    fake_encoder = FakeEncoder()

    documents = ["1", "2", "3", "4"]

    provider = reranker.FastEmbedRerankerProvider()
    monkeypatch.setattr(provider, "_get_model", lambda: fake_encoder)

    rerank_result = provider.rerank("1", documents)
    index = [r[0] for r in rerank_result]
    scores = [r[1] for r in rerank_result]
    assert index == [1, 2, 3, 0]

    assert type(scores[3]) is float and scores[3] > 0.0

    assert len(provider.rerank("1", documents, top_n=2)) == 2
    assert len(provider.rerank("1", documents, top_n=0)) == 0


def test_rerank_empty_and_invalid_inputs(monkeypatch: pytest.MonkeyPatch):
    fake_encoder = FakeEncoder()

    documents = ["1", "2", "3", "4"]

    provider = reranker.FastEmbedRerankerProvider()
    monkeypatch.setattr(provider, "_get_model", lambda: fake_encoder)

    assert len(provider.rerank("1", [])) == 0
    assert len(provider.rerank("", documents)) == 0


def test_rerank_max_chars_truncation(monkeypatch: pytest.MonkeyPatch):
    fake_encoder = FakeEncoder()

    provider = reranker.FastEmbedRerankerProvider()
    monkeypatch.setattr(provider, "_get_model", lambda: fake_encoder)

    original_docs = ["A" * 3000, "B" * 100]
    result = provider.rerank("A", documents=original_docs)
    assert len(fake_encoder._documents[0]) == 1500 and len(original_docs[0]) == 3000


def test_api_reranker_request_and_response(monkeypatch: pytest.MonkeyPatch):
    def mock_handler(request: httpx.Request):
        body = json.loads(request.content)
        assert request.headers["Authorization"].startswith("Bearer")
        assert "model" in body and "query" in body and "documents" in body

        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.45},
                    {"index": 1, "relevance_score": 0.40},
                ]
            },
        )

    def mock_error_handler(request: httpx.Request):
        return httpx.Response(500)

    transport = httpx.MockTransport(handler=mock_handler)
    client = httpx.Client(transport=transport)

    provider = reranker.ApiRerankerProvider(
        model_name="mock_provider",
        api_key="api_key",
        base_url="https://example.com/v1/rerank",
        client=client,
    )

    rerank_result = provider.rerank(query="1", documents=["A", "B", "C"])
    ranks = [r[0] for r in rerank_result]
    assert ranks == [2, 0, 1]

    transport = httpx.MockTransport(handler=mock_error_handler)
    client = httpx.Client(transport=transport)
    provider = reranker.ApiRerankerProvider(
        model_name="mock_provider",
        api_key="api_key",
        base_url="https://example.com/v1/rerank",
        client=client,
    )
    with pytest.raises(httpx.HTTPStatusError):
        provider.rerank(query="1", documents=["A", "B", "C"])


def test_factory_and_provider_interface(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "rerank_provider", "fastembed")

    fast_provider = create_reranker_provider()
    assert type(fast_provider) is reranker.FastEmbedRerankerProvider
    assert fast_provider.model_id

    monkeypatch.setattr(settings, "rerank_provider", "api")

    monkeypatch.setattr(settings, "rerank_api_key", "api_key")
    monkeypatch.setattr(
        settings, "rerank_api_base_url", "https://example.com/v1/rerank"
    )
    api_provider = create_reranker_provider()
    assert type(api_provider) is reranker.ApiRerankerProvider
    assert fast_provider.model_id

    monkeypatch.setattr(settings, "rerank_api_key", None)
    monkeypatch.setattr(
        settings, "rerank_api_base_url", "https://example.com/v1/rerank"
    )
    with pytest.raises(ValueError):
        create_reranker_provider()
    monkeypatch.setattr(settings, "rerank_api_key", "api_key")
    monkeypatch.setattr(settings, "rerank_api_base_url", None)
    with pytest.raises(ValueError):
        create_reranker_provider()


class FakeReranker:
    def __init__(self):
        self._called = 0

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        self._called += 1
        scores = [
            float(Decimal("0.99") - Decimal("0.1") * i) for i in range(len(documents))
        ]
        scores.reverse()
        pairs = [(idx, score) for idx, score in enumerate(scores)]
        pairs.sort(key=lambda kv: (-kv[1], kv[0]))
        return pairs[:top_n]


def test_two_stage_rerank_reorders_and_short_circuits(monkeypatch: pytest.MonkeyPatch):
    fake_reranker = FakeReranker()
    monkeypatch.setattr(retrieval, "_ensure_reranker", lambda: fake_reranker)
    monkeypatch.setattr(retrieval, "_ensure_vector_indexes", lambda: None)

    # monkeypatch.setattr(settings, "rerank_enable", lambda: True)

    result_not_reranked = retrieval._rank_chunks_hybrid(
        ["卡洛斯"], rerank=False, candidate_k=5, mode="bm25"
    )
    assert fake_reranker._called == 0

    result_reranked = retrieval._rank_chunks_hybrid(
        ["卡洛斯"], rerank=True, candidate_k=5, mode="bm25"
    )
    assert fake_reranker._called == 1
    id_not_reranked = [cid for cid, _ in result_not_reranked]
    id_reranked = [cid for cid, _ in result_reranked]
    assert id_not_reranked == list(reversed(id_reranked))
    assert result_reranked[0][1] == pytest.approx(0.99)

    fake_reranker._called = 0
    result_single = retrieval._rank_chunks_hybrid(
        ["卡洛斯"], rerank=True, candidate_k=1, mode="bm25"
    )
    assert fake_reranker._called == 0


class BrokenReranker:
    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]]:
        raise RuntimeError("boom")


def test_rerank_fallback_on_init_and_runtime_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(retrieval, "_ensure_reranker", lambda: None)

    result1 = retrieval._rank_chunks_hybrid(
        ["卡洛斯"], rerank=True, candidate_k=5, mode="bm25"
    )
    result2 = retrieval._rank_chunks_hybrid(
        ["卡洛斯"], rerank=False, candidate_k=5, mode="bm25"
    )
    assert result1 == result2

    broken_reranker = BrokenReranker()
    monkeypatch.setattr(retrieval, "_ensure_reranker", lambda: broken_reranker)

    trace = TurnTrace(request_id="r1", conversation_id="c1")
    broken_result = retrieval._rank_chunks_hybrid(
        ["卡洛斯"], rerank=True, candidate_k=5, mode="bm25", trace=trace
    )
    assert broken_result == result1
    broken_message = False
    for span in trace.spans:
        if span.name == "retrieval:rerank":
            broken_message = (
                "boom" in span.error if span.error is not None else False
            ) and (span.detail["fallback"] is True)
            break
    assert broken_message


class FakeVectorIndex:
    def search(self, query: str, top_k: int = 10, doc_ids: list[str] | None = None):
        return [("kalos#1", 0.9), ("kalos#5", 0.8)]


def test_retrieval_subspans_contextvar_and_wall_ms(
    monkeypatch: pytest.MonkeyPatch,
):
    trace = TurnTrace(request_id="r1", conversation_id="c1")
    tool_span = trace.start_span("tool_call:search_knowledge", kind=KIND_TOOL, step=1)
    tool_span.duration_ms = 100

    fake_reranker = FakeReranker()
    fake_vector_index = FakeVectorIndex()
    monkeypatch.setattr(retrieval, "_ensure_vector_indexes", lambda: fake_vector_index)
    monkeypatch.setattr(retrieval, "_ensure_reranker", lambda: fake_reranker)

    span_id = tool_span.span_id
    
    async def run():
        with bind_trace(trace, parent_span_id=span_id, step=1):
            await asyncio.to_thread(
                retrieval._rank_chunks_hybrid, ["卡洛斯"], mode="hybrid", rerank=True
            )

    asyncio.run(run())

    bm25_span = next((s for s in trace.spans if s.name == "retrieval:bm25"), None)
    vector_span = next((s for s in trace.spans if s.name == "retrieval:vector"), None)
    rrf_span = next((s for s in trace.spans if s.name == "retrieval:rrf"), None)
    rerank_span = next((s for s in trace.spans if s.name == "retrieval:rerank"), None)
    assert (
        bm25_span is not None
        and bm25_span.duration_ms >= 0
        and vector_span is not None
        and vector_span.duration_ms >= 0
        and rrf_span is not None
        and rrf_span.duration_ms >= 0
        and rerank_span is not None
        and rerank_span.duration_ms >= 0
    )

    assert (
        bm25_span.parent_span_id == span_id
        and vector_span.parent_span_id == span_id
        and rrf_span.parent_span_id == span_id
        and rerank_span.parent_span_id == span_id
    )

    assert trace.wall_ms == pytest.approx(100.0)
