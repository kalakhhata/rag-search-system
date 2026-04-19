"""
Shared Pydantic models used across all services.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single text chunk extracted from an ingested document."""

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str
    filename: str
    content: str
    chunk_index: int
    total_chunks: int
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SearchResult(BaseModel):
    """One result item returned by the retrieval pipeline."""

    chunk_id: str
    doc_id: str
    filename: str
    content: str
    score: float
    search_type: Literal["semantic", "keyword", "hybrid"]


class QueryRequest(BaseModel):
    """Request body for POST /ask."""

    query: str
    top_k: int = 5
    use_cache: bool = True


class QueryResponse(BaseModel):
    """Full response from POST /ask."""

    query: str
    answer: str
    sources: list[SearchResult]
    latency_ms: float
    cache_hit: bool


class UploadResponse(BaseModel):
    """Response after a document has been accepted for ingestion."""

    doc_id: str
    filename: str
    chunks_created: int
    status: str
