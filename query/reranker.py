"""
Simple score-based re-ranker.

Sorts results by their combined hybrid score and returns the top-k.
This is intentionally lightweight — a cross-encoder would give better
quality but adds latency and a model dependency.
"""

from __future__ import annotations

import logging

from shared.models import SearchResult

logger = logging.getLogger(__name__)


class SimpleReranker:
    """
    Re-ranks a list of SearchResult objects by score (descending)
    and truncates to top_k.
    """

    def rerank(self, results: list[SearchResult], top_k: int) -> list[SearchResult]:
        """
        Sort results by score and return the top_k.

        Args:
            results: List of SearchResult objects from the retriever.
            top_k:   Maximum number of results to return.

        Returns:
            Re-ranked list of up to top_k SearchResult objects.
        """
        reranked = sorted(results, key=lambda r: r.score, reverse=True)[:top_k]
        logger.debug("Reranked %d results → top %d", len(results), len(reranked))
        return reranked
