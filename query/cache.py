"""
Redis cache for query results.

Cache key = sha256(normalised query string).
Values are stored as JSON with a TTL of REDIS_TTL_SECONDS.
"""

from __future__ import annotations

import hashlib
import json
import logging

import redis.asyncio as aioredis

from shared.config import settings
from shared.models import QueryResponse

logger = logging.getLogger(__name__)


class RedisCache:
    """
    Async Redis cache for QueryResponse objects.

    Must call connect() before use and close() on shutdown.
    """

    def __init__(self) -> None:
        self._client: aioredis.Redis | None = None

    async def connect(self) -> None:
        """Open the async Redis connection."""
        self._client = aioredis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        logger.info("Redis cache connected — %s:%d", settings.redis_host, settings.redis_port)

    async def close(self) -> None:
        """Close the Redis connection."""
        if self._client:
            await self._client.aclose()
            self._client = None

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _make_key(query: str) -> str:
        """Return a deterministic cache key for the given query."""
        normalised = query.strip().lower()
        digest = hashlib.sha256(normalised.encode()).hexdigest()
        return f"rag:query:{digest}"

    # ── public API ────────────────────────────────────────────────────────────

    async def get(self, query: str) -> QueryResponse | None:
        """
        Retrieve a cached QueryResponse.

        Args:
            query: Raw query string.

        Returns:
            QueryResponse if cached, else None.
        """
        if self._client is None:
            return None
        try:
            key = self._make_key(query)
            raw = await self._client.get(key)
            if raw:
                logger.debug("Cache HIT for key %s", key)
                return QueryResponse(**json.loads(raw))
        except Exception as exc:
            logger.warning("Cache get error: %s", exc)
        return None

    async def set(self, query: str, response: QueryResponse) -> None:
        """
        Store a QueryResponse in Redis with the configured TTL.

        Args:
            query:    Raw query string used to derive the cache key.
            response: The QueryResponse object to cache.
        """
        if self._client is None:
            return
        try:
            key = self._make_key(query)
            await self._client.set(
                key,
                response.model_dump_json(),
                ex=settings.redis_ttl_seconds,
            )
            logger.debug("Cache SET for key %s (TTL=%ds)", key, settings.redis_ttl_seconds)
        except Exception as exc:
            logger.warning("Cache set error: %s", exc)
