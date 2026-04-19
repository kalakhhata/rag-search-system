"""
Query Service — FastAPI application.

Endpoints
---------
GET  /search?q=...&top_k=5   Hybrid search, returns ranked SearchResult list.
POST /ask                     Full RAG pipeline — returns answer + sources.
GET  /health                  Liveness probe.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Query

from query.cache import RedisCache
from query.rag import RAGPipeline
from query.reranker import SimpleReranker
from query.retriever import HybridRetriever
from shared.config import settings
from shared.db import close_pool, get_pool
from shared.models import QueryRequest, QueryResponse, SearchResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_retriever: HybridRetriever | None = None
_reranker: SimpleReranker | None = None
_pipeline: RAGPipeline | None = None
_cache: RedisCache | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _retriever, _reranker, _pipeline, _cache
    _retriever = HybridRetriever()
    _reranker = SimpleReranker()
    _pipeline = RAGPipeline()
    _cache = RedisCache()
    await _cache.connect()
    await get_pool()
    logger.info("Query service ready")
    yield
    if _cache:
        await _cache.close()
    await close_pool()
    logger.info("Query service shut down")


app = FastAPI(title="RAG Query Service", version="1.0.0", lifespan=lifespan)


@app.get("/search", response_model=list[SearchResult])
async def search(
    q: str = Query(..., description="Search query string"),
    top_k: int = Query(default=5, ge=1, le=50),
) -> list[SearchResult]:
    """
    Hybrid semantic + keyword search over indexed documents.

    Returns a ranked list of matching chunks (no LLM call).
    """
    if _retriever is None or _reranker is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    start = time.perf_counter()
    results = await _retriever.hybrid_search(q, top_k * 2)
    reranked = _reranker.rerank(results, top_k)
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "search q=%r top_k=%d hits=%d latency=%.1fms", q, top_k, len(reranked), latency_ms
    )
    return reranked


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest) -> QueryResponse:
    """
    Full RAG pipeline: retrieve → rerank → generate.

    Results are cached in Redis by query hash.  Set use_cache=false to bypass.
    """
    if _retriever is None or _reranker is None or _pipeline is None or _cache is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    start = time.perf_counter()

    # ── cache check ───────────────────────────────────────────────────────────
    if request.use_cache:
        cached = await _cache.get(request.query)
        if cached is not None:
            hit_latency_ms = (time.perf_counter() - start) * 1000
            # Build a fresh response so cache_hit/latency reflect *this* request
            # without mutating the cached Pydantic object.
            hit_response = QueryResponse(
                query=cached.query,
                answer=cached.answer,
                sources=cached.sources,
                latency_ms=hit_latency_ms,
                cache_hit=True,
            )
            # Audit log the cache hit so /metrics stays accurate.
            try:
                pool = await get_pool()
                async with pool.acquire() as conn:
                    await conn.execute(
                        "INSERT INTO query_log (query_text, latency_ms, cache_hit) VALUES ($1, $2, $3)",
                        request.query,
                        hit_latency_ms,
                        True,
                    )
            except Exception as exc:
                logger.warning("Failed to write query_log (cache hit): %s", exc)
            logger.info("ask cache HIT q=%r latency=%.1fms", request.query, hit_latency_ms)
            return hit_response

    # ── retrieval + generation ────────────────────────────────────────────────
    results = await _retriever.hybrid_search(request.query, request.top_k * 2)
    reranked = _reranker.rerank(results, settings.top_k_rerank)
    answer = await _pipeline.answer(request.query, reranked)

    latency_ms = (time.perf_counter() - start) * 1000

    response = QueryResponse(
        query=request.query,
        answer=answer,
        sources=reranked,
        latency_ms=latency_ms,
        cache_hit=False,
    )

    # ── cache write ───────────────────────────────────────────────────────────
    if request.use_cache:
        await _cache.set(request.query, response)

    # ── audit log ─────────────────────────────────────────────────────────────
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO query_log (query_text, latency_ms, cache_hit) VALUES ($1, $2, $3)",
                request.query,
                latency_ms,
                response.cache_hit,
            )
    except Exception as exc:
        logger.warning("Failed to write query_log: %s", exc)

    logger.info(
        "ask q=%r latency=%.1fms sources=%d", request.query, latency_ms, len(reranked)
    )
    return response


@app.get("/health")
async def health() -> dict:
    """Liveness probe."""
    return {"status": "ok", "service": "query"}
