"""
BM25 keyword search index backed by rank-bm25.

The tokenised corpus and chunk-ID list are persisted as a JSON file
alongside the FAISS index so the worker can reload state on restart.
"""

from __future__ import annotations

import json
import logging
import os
import re

from rank_bm25 import BM25Okapi

from shared.config import settings

logger = logging.getLogger(__name__)


class BM25Store:
    """
    Wraps BM25Okapi with disk persistence.

    Files written to disk:
        <corpus_path>   — JSON file containing chunk_ids + tokenised corpus.
                          Defaults to <faiss_index_path>_bm25_corpus.json.

    Args:
        corpus_path: Override the default corpus file path.  Useful for
                     testing isolated instances without module reloads.
    """

    def __init__(self, corpus_path: str | None = None) -> None:
        self._corpus_path: str = (
            corpus_path
            if corpus_path is not None
            else settings.faiss_index_path + "_bm25_corpus.json"
        )
        self._chunk_ids: list[str] = []
        self._tokenised_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    # ── persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        if os.path.exists(self._corpus_path):
            try:
                with open(self._corpus_path, "r") as fh:
                    data = json.load(fh)
                self._chunk_ids = data["chunk_ids"]
                self._tokenised_corpus = data["tokenised_corpus"]
                if self._tokenised_corpus:
                    self._bm25 = BM25Okapi(self._tokenised_corpus)
                logger.info(
                    "Loaded BM25 corpus — %d documents from %s",
                    len(self._chunk_ids),
                    self._corpus_path,
                )
            except Exception as exc:
                logger.error("Failed to load BM25 corpus (%s) — starting fresh.", exc)

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self._corpus_path) or ".", exist_ok=True)
        tmp = self._corpus_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(
                {
                    "chunk_ids": self._chunk_ids,
                    "tokenised_corpus": self._tokenised_corpus,
                },
                fh,
            )
        os.replace(tmp, self._corpus_path)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        """Lowercase + split on non-alphanumeric characters."""
        return re.findall(r"[a-z0-9]+", text.lower())

    # ── write ─────────────────────────────────────────────────────────────────

    def add_documents(self, chunk_ids: list[str], texts: list[str]) -> None:
        """
        Add documents to the BM25 index and persist.

        Args:
            chunk_ids: Ordered list of chunk IDs.
            texts:     Corresponding raw text strings.
        """
        tokenised = [self._tokenise(t) for t in texts]
        self._chunk_ids.extend(chunk_ids)
        self._tokenised_corpus.extend(tokenised)
        self._bm25 = BM25Okapi(self._tokenised_corpus)
        self._save()
        logger.info(
            "Added %d docs to BM25 — total: %d", len(chunk_ids), len(self._chunk_ids)
        )

    # ── read ──────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """
        Return the top_k best-matching chunks by BM25 score.

        Args:
            query:  Raw query string.
            top_k:  Maximum number of results.

        Returns:
            List of (chunk_id, score) tuples sorted by score descending.
            Chunks with score == 0 are omitted.
        """
        if self._bm25 is None or not self._chunk_ids:
            return []

        tokens = self._tokenise(query)
        scores = self._bm25.get_scores(tokens)

        k = min(top_k, len(self._chunk_ids))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        return [
            (self._chunk_ids[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]
