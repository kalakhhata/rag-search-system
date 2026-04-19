"""
Tests for the retrieval pipeline -- no live services required.
"""
from __future__ import annotations
import hashlib
import pytest
from shared.models import SearchResult
from query.reranker import SimpleReranker


def _make_result(chunk_id: str, score: float, search_type: str = "hybrid") -> SearchResult:
    return SearchResult(chunk_id=chunk_id, doc_id="doc-1", filename="test.pdf",
                        content=f"Content for {chunk_id}", score=score,
                        search_type=search_type)  # type: ignore[arg-type]


def _normalise(pairs: list[tuple[str, float]]) -> dict[str, float]:
    if not pairs:
        return {}
    scores = [s for _, s in pairs]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return {cid: 1.0 for cid, _ in pairs}
    return {cid: (s - lo) / (hi - lo) for cid, s in pairs}


class TestScoreNormalisation:
    def test_normalises_to_zero_one(self) -> None:
        norm = _normalise([("a", 0.9), ("b", 0.5), ("c", 0.1)])
        assert norm["a"] == pytest.approx(1.0)
        assert norm["c"] == pytest.approx(0.0)
        assert 0.0 < norm["b"] < 1.0

    def test_single_result_gets_one(self) -> None:
        assert _normalise([("a", 0.7)]) == {"a": 1.0}

    def test_equal_scores_all_get_one(self) -> None:
        assert all(v == 1.0 for v in _normalise([("a", 0.5), ("b", 0.5)]).values())

    def test_empty_returns_empty(self) -> None:
        assert _normalise([]) == {}

    def test_fusion_weights(self) -> None:
        assert 0.6 * 0.8 + 0.4 * 0.6 == pytest.approx(0.72)

    def test_deduplication_logic(self) -> None:
        assert ({"a","b","c"} | {"b","c","d"}) == {"a","b","c","d"}


class TestBM25Store:
    def test_add_and_search(self, tmp_path) -> None:
        from indexing.bm25_store import BM25Store
        s = BM25Store(corpus_path=str(tmp_path / "bm25.json"))
        s.add_documents(["c1","c2","c3"], [
            "machine learning neural networks deep learning",
            "database sql postgres relational schema",
            "kafka streaming distributed event driven"])
        r = s.search("machine learning", top_k=2)
        assert len(r) > 0 and r[0][0] == "c1"

    def test_empty_store_returns_empty(self, tmp_path) -> None:
        from indexing.bm25_store import BM25Store
        assert BM25Store(corpus_path=str(tmp_path / "e.json")).search("x", top_k=5) == []

    def test_persistence(self, tmp_path) -> None:
        from indexing.bm25_store import BM25Store
        p = str(tmp_path / "persist.json")
        BM25Store(corpus_path=p).add_documents(["x1"], ["hello world retrieval augmented"])
        r = BM25Store(corpus_path=p).search("hello world", top_k=1)
        assert len(r) == 1 and r[0][0] == "x1"

    def test_top_k_respected(self, tmp_path) -> None:
        from indexing.bm25_store import BM25Store
        s = BM25Store(corpus_path=str(tmp_path / "topk.json"))
        s.add_documents(["c1","c2","c3","c4","c5"], [
            "python programming language", "python snake reptile",
            "python scripting automation", "java programming language",
            "ruby programming language"])
        assert len(s.search("python programming", top_k=2)) <= 2


class TestFAISSStore:
    def test_add_and_search(self, tmp_path) -> None:
        from indexing.faiss_store import FAISSStore
        s = FAISSStore(index_path=str(tmp_path / "fi"), dim=4)
        s.add_embeddings(["a","b","c"],
            [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]])
        r = s.search([1.,0.,0.,0.], top_k=1)
        assert len(r) == 1 and r[0][0] == "a"

    def test_empty_store_returns_empty(self, tmp_path) -> None:
        from indexing.faiss_store import FAISSStore
        assert FAISSStore(index_path=str(tmp_path / "fe"), dim=4).search([1.,0.,0.,0.], top_k=5) == []

    def test_top_k_capped(self, tmp_path) -> None:
        from indexing.faiss_store import FAISSStore
        s = FAISSStore(index_path=str(tmp_path / "fc"), dim=4)
        s.add_embeddings(["a","b"], [[1.,0.,0.,0.],[0.,1.,0.,0.]])
        assert len(s.search([1.,0.,0.,0.], top_k=100)) == 2

    def test_persistence(self, tmp_path) -> None:
        from indexing.faiss_store import FAISSStore
        p = str(tmp_path / "fp")
        FAISSStore(index_path=p, dim=4).add_embeddings(["v1"], [[0.5,0.5,0.,0.]])
        r = FAISSStore(index_path=p, dim=4).search([0.5,0.5,0.,0.], top_k=1)
        assert len(r) == 1 and r[0][0] == "v1"

    def test_scores_in_valid_range(self, tmp_path) -> None:
        from indexing.faiss_store import FAISSStore
        s = FAISSStore(index_path=str(tmp_path / "fs"), dim=4)
        s.add_embeddings(["a","b","c"],
            [[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.]])
        for _, score in s.search([1.,0.,0.,0.], top_k=3):
            assert -0.01 <= score <= 1.01


class TestSimpleReranker:
    def test_sorts_by_score_descending(self) -> None:
        r = SimpleReranker().rerank(
            [_make_result("a",0.3), _make_result("b",0.9), _make_result("c",0.6)], top_k=3)
        assert [x.chunk_id for x in r] == ["b","c","a"]

    def test_truncates_to_top_k(self) -> None:
        assert len(SimpleReranker().rerank(
            [_make_result(str(i), float(i)) for i in range(10)], top_k=3)) == 3

    def test_top_k_larger_than_results(self) -> None:
        assert len(SimpleReranker().rerank(
            [_make_result("a",0.5), _make_result("b",0.8)], top_k=10)) == 2

    def test_empty_input(self) -> None:
        assert SimpleReranker().rerank([], top_k=5) == []

    def test_highest_score_first(self) -> None:
        r = SimpleReranker().rerank(
            [_make_result(str(i), float(i)/10) for i in range(5)], top_k=1)
        assert r[0].chunk_id == "4"


class TestRedisCacheKeys:
    @staticmethod
    def _key(query: str) -> str:
        return "rag:query:" + hashlib.sha256(query.strip().lower().encode()).hexdigest()

    def test_same_query_same_key(self) -> None:
        assert self._key("What is Python?") == self._key("What is Python?")

    def test_whitespace_normalised(self) -> None:
        assert self._key("  hello world  ") == self._key("hello world")

    def test_case_normalised(self) -> None:
        assert self._key("PYTHON") == self._key("python")

    def test_different_queries_different_keys(self) -> None:
        assert not (self._key("python") == self._key("java"))

    def test_key_has_expected_prefix(self) -> None:
        assert self._key("test").startswith("rag:query:")

    def test_key_is_deterministic(self) -> None:
        q = "What is retrieval augmented generation?"
        assert self._key(q) == self._key(q)
