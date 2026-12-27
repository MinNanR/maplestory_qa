import pytest

from backend.knowledge.hybrid import rrf_fuse
from backend.knowledge.glossary import expand_query

from backend.knowledge import retrieval as retrieval
from backend.config import settings


def test_rrf_consensus_beats_single_rank1(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "rerank_enable", False)
    
    ranked_lists = [
        [("a", 0.9), ("b", 0.8)],
        [("c", 0.9), ("b", 0.8)],
    ]
    rrf_list = rrf_fuse(ranked_lists=ranked_lists)
    assert [cid for cid, _ in rrf_list] == ["b", "a", "c"]


def test_rrf_dedup_and_tie_break(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "rerank_enable", False)
    
    ranked_lists = [
        [("b", 0.9), ("b", 0.8), ("a", 0.7)],
        [("a", 0.9), ("b", 0.8)],
    ]
    rrf_list = rrf_fuse(ranked_lists=ranked_lists)
    assert [cid for cid, _ in rrf_list] == ["a", "b"]
    expected = 1 / 61 + 1 / 62
    assert rrf_list[0][1] == pytest.approx(expected)
    assert rrf_list[1][1] == pytest.approx(expected)


def test_rrf_empty_and_validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "rerank_enable", False)
    
    ranked_list = [[], [("a", 0.8), ("b", 0.7), ("c", 0.6)]]
    rrf_list = rrf_fuse(ranked_lists=ranked_list)
    assert rrf_list[0][0] == "a" and rrf_list[1][0] == "b" and rrf_list[2][0] == "c"

    assert len(rrf_fuse(ranked_lists=[])) == 0
    assert len(rrf_fuse(ranked_lists=ranked_list, top_k=1)) == 1
    with pytest.raises(ValueError):
        rrf_fuse(ranked_lists=ranked_list, weights=[0.5])
    with pytest.raises(ValueError):
        rrf_fuse(ranked_lists=ranked_list, k=0)


def test_glossary_chinese_and_ascii_boundary():
    expanded_str, hit_keys = expand_query("卡洛斯嘴炮机制")
    assert "激光吐息" in expanded_str and "嘴炮" in hit_keys

    expanded_str, hit_keys = expand_query("boss FMA 机制")
    assert "Full Map Attack" in expanded_str and "FMA" in hit_keys

    expanded_str, hit_keys = expand_query("afma1")
    assert expanded_str == "afma1" and len(hit_keys) == 0


def test_glossary_dedup_existing_alias():
    expanded_str, hit_keys = expand_query("打狗 卡洛斯")
    assert (
        "Kalos" in expanded_str
        and "卡洛斯" not in expanded_str.replace("打狗 卡洛斯", "")
        and "打狗" in hit_keys
    )

    expanded_str, hit_keys = expand_query("打狗的时候", glossary={})
    assert expanded_str == "打狗的时候" and hit_keys == []


def test_glossary_empty_or_no_hit():
    expanded_str, hit_keys = expand_query("卡琳")
    assert expanded_str == "卡琳" and len(hit_keys) == 0

    assert expand_query("") == ("", [])


class FakeVectorIndex:
    def __init__(self):
        self._used = False

    def search(self, query: str, top_k: int = 10, doc_ids: list[str] = None):
        self._used = True
        self._query = query
        self._doc_ids = doc_ids
        return [("kalos#5", 0.99)]


def test_mode_switch_and_lazy_load(monkeypatch: pytest.MonkeyPatch):

    fake_vector_index = FakeVectorIndex()
    monkeypatch.setattr(retrieval, "_ensure_vector_indexes", lambda: fake_vector_index)
    monkeypatch.setattr(settings, "rerank_enable", False)

    retrieval._rank_chunks_hybrid(queries=["kalos"], mode="bm25")
    assert not fake_vector_index._used

    rank_result = retrieval._rank_chunks_hybrid(queries=["kalos"], mode="vector")
    assert rank_result[0][0] == "kalos#5"

    rank_result = retrieval._rank_chunks_hybrid(queries=["kalos"], mode="hybrid")
    chunk_ids = [r[0] for r in rank_result]
    assert len(chunk_ids) > 1 and "kalos#5" in chunk_ids


def test_search_fall_back(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(retrieval, "_ensure_vector_indexes", lambda: None)
    monkeypatch.setattr(settings, "rerank_enable", False)

    rank_hybrid = retrieval._rank_chunks_hybrid(queries=["卡洛斯"], mode="hybrid")
    rank_bm25 = retrieval._rank_chunks_hybrid(queries=["卡洛斯"], mode="bm25")
    
    assert [c[0] for c in rank_hybrid] == [c[0] for c in rank_bm25]


def test_glossary(monkeypatch: pytest.MonkeyPatch):
    fake_vector_index = FakeVectorIndex()
    monkeypatch.setattr(retrieval, "_ensure_vector_indexes", lambda: fake_vector_index)
    monkeypatch.setattr(settings, "rerank_enable", False)

    retrieval.retrieve_chunks_in_doc(["嘴炮"], doc_id="kalos", mode="hybrid")
    assert (
        fake_vector_index._doc_ids == ["kalos"]
        and "激光吐息" in fake_vector_index._query
    )
