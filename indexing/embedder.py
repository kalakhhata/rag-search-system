"""
OpenAI embedding generator with batching and exponential-back-off retry.
"""

from __future__ import annotations

import asyncio
import logging

from openai import AsyncOpenAI, RateLimitError

from shared.config import settings

logger = logging.getLogger(__name__)

_BATCH_SIZE = 100


class OpenAIEmbedder:
    """
    Wraps the OpenAI Embeddings API.

    Supports batched requests (up to 100 texts per call) and retries on
    rate-limit errors with exponential back-off.
    """

    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts, processing up to 100 at a time.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            Corresponding list of embedding vectors (list[float]).
        """
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), _BATCH_SIZE):
            batch = texts[i : i + _BATCH_SIZE]
            embeddings = await self._embed_with_retry(batch)
            all_embeddings.extend(embeddings)
        return all_embeddings

    async def _embed_with_retry(
        self, texts: list[str], max_retries: int = 6
    ) -> list[list[float]]:
        """Call the OpenAI API with exponential back-off on rate limits."""
        for attempt in range(max_retries):
            try:
                response = await self._client.embeddings.create(
                    model=settings.embedding_model,
                    input=texts,
                )
                return [item.embedding for item in response.data]
            except RateLimitError:
                wait = 2.0 ** attempt
                logger.warning(
                    "OpenAI rate limit hit — retrying in %.1fs (attempt %d/%d)",
                    wait,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(wait)
            except Exception as exc:
                logger.error("Embedding error (attempt %d): %s", attempt + 1, exc)
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2.0 ** attempt)
        raise RuntimeError(f"Embedding failed after {max_retries} retries")
