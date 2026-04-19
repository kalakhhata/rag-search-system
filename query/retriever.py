"""
Hybrid retriever — semantic (FAISS) + keyword (BM25) search.

Score fusion:
    hybrid_score = 0.6 * normalised_semantic + 0.4 * normalised_keyword

Both score vectors are min-max normalised to [0, 1] before fusion.
Results are deduplicated by chunk_id and sorted by hybrid_score descending.
"""

from __future__ import annotations

import logging

from indexing.bm25_store import BM25Store
from indexing.embedder import OpenAIEmbedder
from indexing.faiss_store import FAISSStore
from shared.config import settings
from shared.db import get_pool
from shared.models import SearchResult

logger = logging.getLogger(__name__)

_SEMANTIC_WEIGHT = 0.6
_KEYWORD_WEIGHT = 0.4


class HybridRetriever:
    """
    Combines FAISS vector search and BM25 keyword search into a single
    ranked result list using weighted score fusion.
    """

    def __init__(self) -> None:
        self._faiss = FAISSStore()
        self._bm25 = BM25Store()
        self._embedder = OpenAIEmbedder()

    # ── internal helpers ──────────────────────────────────────────────────────

    async def _fetch_chunk_metadata(
        self, chunk_ids: list[str]
    ) -> dict[str, dict[str, str]]:
        """
        Fetch content + doc metadata for a list of chunk IDs from PostgreSQL.

        Returns a dict keyed by chunk_id with keys: doc_id, content, filename.
        """
        if not chunk_ids:
            return {}
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT chunk_id, doc_id, content FROM chunks WHERE chunk_id = ANY($1)",
                chunk_ids,
            )
            doc_ids = list({r["doc_id"] for r in rows})
            docs = await conn.fetch(
                "SELECT doc_id, filename FROM documents WHERE doc_id = ANY($1)",
                doc_ids,
            )
        doc_map = {d["doc_id"]: d["filename"] for d in docs}
        return {
            r["chunk_id"]: {
                "doc_id": r["doc_id"],
                "content": r["content"],
                "filename": doc_map.get(r["doc_id"], "unknown"),
            }
            for r in rows
        }

    @staticmethod
    def _normalise(results: list[tuple[str, float]]) -> dict[str, float]:
        """Min-max normalise scores to [0, 1]."""
        if not results:
            return {}
        scores = [s for _, s in results]
        lo, hi = min(scores), max(scores)
        if hi == lo:
            return {cid: 1.0 for cid, _ in results}
        return {cid: (s - lo) / (hi - lo) for cid, s in results}

    # ── public search methods ─────────────────────────────────────────────────

    async def semantic_search(self, query: str, top_k: int) -> list[SearchResult]:
        """
        FAISS cosine-similarity search.

        Args:
            query:  Raw query string.
            top_k:  Number of results to return.

        Returns:
            List of SearchResult with search_type='semantic'.
        """
        embeddings = await self._embedder.embed_batch([query])
        raw = self._faiss.search(embeddings[0], top_k)
        if not raw:
            return []
        metadata = await self._fetch_chunk_metadata([cid for cid, _ in raw])
        results: list[SearchResult] = []
        for chunk_id, score in raw:
            if chunk_id in metadata:
                m = metadata[chunk_id]
                results.append(
                    SearchResult(
                        chunk_id=chunk_id,
                        doc_id=m["doc_id"],
                        filename=m["filename"],
                        content=m["content"],
                        score=score,
                        search_type="semantic",
                    )
                )
        return results

    async def keyword_search(self, query: str, top_k: int) -> list[SearchResult]:
        """
        BM25 keyword search.

        Args:
            query:  Raw query string.
            top_k:  Number of results to return.

        Returns:
            List of SearchResult with search_type='keyword'.
        """
        raw = self._bm25.search(query, top_k)
        if not raw:
            return []
        metadata = await self._fetch_chunk_metadata([cid for cid, _ in raw])
        results: list[SearchResult] = []
        for chunk_id, score in raw:
            if chunk_id in metadata:
                m = metadata[chunk_id]
                results.append(
                    SearchResult(
                        chunk_id=chunk_id,
                        doc_id=m["doc_id"],
                        filename=m["filename"],
                        content=m["content"],
                        score=score,
                        search_type="keyword",
                    )
                )
        return results

    async def hybrid_search(self, query: str, top_k: int) -> list[SearchResult]:
        """
        Fuse semantic and keyword results using weighted score normalisation.

        Algorithm:
        1. Retrieve up to 2*top_k results from each engine.
        2. Min-max normalise each score list to [0, 1].
        3. Compute hybrid_score = 0.6*sem + 0.4*kw for every unique chunk.
        4. Deduplicate by chunk_id, sort by hybrid_score, return top_k.

        Args:
            query:  Raw query string.
            top_k:  Final number of results to return.

        Returns:
            List of SearchResult with search_type='hybrid'.
        """
        fetch_k = top_k * 2
        sem_raw = self._faiss.search(
            (await self._embedder.embed_batch([query]))[0], fetch_k
        )
        kw_raw = self._bm25.search(query, fetch_k)

        sem_norm = self._normalise(sem_raw)
        kw_norm = self._normalise(kw_raw)

        all_ids = list(set(sem_norm.keys()) | set(kw_norm.keys()))
        if not all_ids:
            return []

        metadata = await self._fetch_chunk_metadata(all_ids)

        fused: list[SearchResult] = []
        for chunk_id in all_ids:
            if chunk_id not in metadata:
                continue
            m = metadata[chunk_id]
            score = (
                _SEMANTIC_WEIGHT * sem_norm.get(chunk_id, 0.0)
                + _KEYWORD_WEIGHT * kw_norm.get(chunk_id, 0.0)
            )
            fused.append(
                SearchResult(
                    chunk_id=chunk_id,
                    doc_id=m["doc_id"],
                    filename=m["filename"],
                    content=m["content"],
                    score=score,
                    search_type="hybrid",
                )
            )

        fused.sort(key=lambda r: r.score, reverse=True)
        return fused[:top_k]
