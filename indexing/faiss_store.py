"""
FAISS vector index management.

Uses IndexFlatIP (inner-product / cosine similarity when vectors are L2-
normalised) for exact nearest-neighbour search.  The index and the chunk-ID
mapping are persisted to disk after every write so the indexing worker can
be restarted without data loss.
"""

from __future__ import annotations

import json
import logging
import os

import faiss
import numpy as np

from shared.config import settings

logger = logging.getLogger(__name__)


class FAISSStore:
    """
    Manages a FAISS IndexFlatIP for cosine-similarity search.

    Args:
        index_path: Override the default index file prefix.  Two files are
                    written: <index_path>.faiss and <index_path>_ids.json.
                    Defaults to settings.faiss_index_path.
        dim:        Vector dimension.  Defaults to settings.faiss_dim.
    """

    def __init__(
        self,
        index_path: str | None = None,
        dim: int | None = None,
    ) -> None:
        self._dim: int = dim if dim is not None else settings.faiss_dim
        base = index_path if index_path is not None else settings.faiss_index_path
        self._index_path: str = base + ".faiss"
        self._ids_path: str = base + "_ids.json"
        self._index: faiss.IndexFlatIP
        self._chunk_ids: list[str] = []
        self._load()

    # ── persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load index from disk if both files exist; otherwise initialise fresh."""
        if os.path.exists(self._index_path) and os.path.exists(self._ids_path):
            try:
                self._index = faiss.read_index(self._index_path)
                with open(self._ids_path, "r") as fh:
                    self._chunk_ids = json.load(fh)
                logger.info(
                    "Loaded FAISS index — %d vectors from %s",
                    self._index.ntotal,
                    self._index_path,
                )
                return
            except Exception as exc:
                logger.error("Failed to load FAISS index (%s) — starting fresh.", exc)
        self._init_new()

    def _init_new(self) -> None:
        self._index = faiss.IndexFlatIP(self._dim)
        self._chunk_ids = []
        logger.info("Initialised new FAISS IndexFlatIP (dim=%d)", self._dim)

    def _save(self) -> None:
        """Persist the index and ID list to disk atomically (write-then-rename)."""
        os.makedirs(os.path.dirname(self._index_path) or ".", exist_ok=True)
        tmp_index = self._index_path + ".tmp"
        tmp_ids = self._ids_path + ".tmp"
        faiss.write_index(self._index, tmp_index)
        with open(tmp_ids, "w") as fh:
            json.dump(self._chunk_ids, fh)
        os.replace(tmp_index, self._index_path)
        os.replace(tmp_ids, self._ids_path)

    # ── write ─────────────────────────────────────────────────────────────────

    def add_embeddings(
        self, chunk_ids: list[str], embeddings: list[list[float]]
    ) -> None:
        """
        Add embeddings to the index and persist.

        Vectors are L2-normalised before insertion so that inner-product
        scores are equivalent to cosine similarity (range [0, 1]).

        Args:
            chunk_ids:  Ordered list of chunk IDs corresponding to embeddings.
            embeddings: List of embedding vectors (each of length dim).
        """
        if not embeddings:
            return
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._chunk_ids.extend(chunk_ids)
        self._save()
        logger.info(
            "Added %d vectors — total in index: %d", len(chunk_ids), self._index.ntotal
        )

    # ── read ──────────────────────────────────────────────────────────────────

    def search(
        self, query_embedding: list[float], top_k: int
    ) -> list[tuple[str, float]]:
        """
        Return the top_k most similar chunks by cosine similarity.

        Args:
            query_embedding: Query vector of length dim.
            top_k:           Number of results to return.

        Returns:
            List of (chunk_id, score) tuples sorted by score descending.
        """
        if self._index.ntotal == 0:
            return []

        query_vec = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)

        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)

        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self._chunk_ids):
                results.append((self._chunk_ids[int(idx)], float(score)))
        return results
