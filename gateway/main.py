"""
API Gateway — FastAPI reverse proxy.

Routes all inbound traffic to downstream services:
    POST /upload  →  ingestion service  /upload
    GET  /search  →  query service      /search
    POST /ask     →  query service      /ask
    GET  /health  →  aggregated health check
    GET  /metrics →  cached latency statistics
"""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Deque

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from shared.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_HTTP_TIMEOUT = httpx.Timeout(60.0, connect=5.0)
_HEALTH_TIMEOUT = httpx.Timeout(5.0)

# Rolling window of the last 1 000 request latencies per endpoint
_latency_log: Deque[dict] = deque(maxlen=1000)

_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _http_client
    _http_client = httpx.AsyncClient(timeout=_HTTP_TIMEOUT)
    logger.info("Gateway ready — ingestion=%s  query=%s",
                settings.ingestion_service_url, settings.query_service_url)
    yield
    if _http_client:
        await _http_client.aclose()
    logger.info("Gateway shut down")


app = FastAPI(title="RAG API Gateway", version="1.0.0", lifespan=lifespan)


# ── helpers ───────────────────────────────────────────────────────────────────

def _record(endpoint: str, latency_ms: float) -> None:
    _latency_log.append({"endpoint": endpoint, "latency_ms": latency_ms})


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = int(len(sorted_vals) * p / 100)
    idx = min(idx, len(sorted_vals) - 1)
    return sorted_vals[idx]


# ── routes ────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload(request: Request) -> JSONResponse:
    """Proxy POST /upload → ingestion service."""
    if _http_client is None:
        raise HTTPException(status_code=503, detail="Gateway not initialised")

    body = await request.body()
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in {"host", "content-length"}
    }

    start = time.perf_counter()
    try:
        resp = await _http_client.post(
            f"{settings.ingestion_service_url}/upload",
            content=body,
            headers=headers,
        )
    except httpx.RequestError as exc:
        logger.error("Ingestion service unreachable: %s", exc)
        raise HTTPException(status_code=503, detail=f"Ingestion service unavailable: {exc}")

    latency_ms = (time.perf_counter() - start) * 1000
    _record("/upload", latency_ms)
    logger.info("POST /upload → %d  %.1fms", resp.status_code, latency_ms)
    return JSONResponse(content=resp.json(), status_code=resp.status_code)


@app.get("/search")
async def search(request: Request) -> JSONResponse:
    """Proxy GET /search → query service."""
    if _http_client is None:
        raise HTTPException(status_code=503, detail="Gateway not initialised")

    params = dict(request.query_params)
    start = time.perf_counter()
    try:
        resp = await _http_client.get(
            f"{settings.query_service_url}/search",
            params=params,
        )
    except httpx.RequestError as exc:
        logger.error("Query service unreachable: %s", exc)
        raise HTTPException(status_code=503, detail=f"Query service unavailable: {exc}")

    latency_ms = (time.perf_counter() - start) * 1000
    _record("/search", latency_ms)
    logger.info("GET /search q=%r → %d  %.1fms", params.get("q"), resp.status_code, latency_ms)
    return JSONResponse(content=resp.json(), status_code=resp.status_code)


@app.post("/ask")
async def ask(request: Request) -> JSONResponse:
    """Proxy POST /ask → query service."""
    if _http_client is None:
        raise HTTPException(status_code=503, detail="Gateway not initialised")

    body = await request.json()
    start = time.perf_counter()
    try:
        resp = await _http_client.post(
            f"{settings.query_service_url}/ask",
            json=body,
        )
    except httpx.RequestError as exc:
        logger.error("Query service unreachable: %s", exc)
        raise HTTPException(status_code=503, detail=f"Query service unavailable: {exc}")

    latency_ms = (time.perf_counter() - start) * 1000
    _record("/ask", latency_ms)
    logger.info("POST /ask → %d  %.1fms", resp.status_code, latency_ms)
    return JSONResponse(content=resp.json(), status_code=resp.status_code)


@app.get("/health")
async def health() -> dict:
    """Aggregate health check — probes all downstream services."""
    checks: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=_HEALTH_TIMEOUT) as client:
        for name, url in [
            ("ingestion", settings.ingestion_service_url),
            ("query", settings.query_service_url),
        ]:
            try:
                resp = await client.get(f"{url}/health")
                checks[name] = "ok" if resp.status_code == 200 else "degraded"
            except Exception:
                checks[name] = "unreachable"

    overall = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": overall, "services": checks}


@app.get("/metrics")
async def metrics() -> dict:
    """Return p50 / p99 / avg latency stats per endpoint from the rolling window."""
    if not _latency_log:
        return {"message": "No requests recorded yet"}

    by_endpoint: dict[str, list[float]] = {}
    for entry in _latency_log:
        by_endpoint.setdefault(entry["endpoint"], []).append(entry["latency_ms"])

    stats: dict[str, dict] = {}
    for ep, latencies in by_endpoint.items():
        stats[ep] = {
            "count": len(latencies),
            "p50_ms": round(_percentile(latencies, 50), 2),
            "p95_ms": round(_percentile(latencies, 95), 2),
            "p99_ms": round(_percentile(latencies, 99), 2),
            "avg_ms": round(sum(latencies) / len(latencies), 2),
        }

    return {"window_size": len(_latency_log), "latency_stats": stats}
