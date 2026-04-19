"""
Ingestion Service — FastAPI application.

Endpoints
---------
POST /upload   Accept a PDF or TXT file, parse + chunk it, persist chunks to
               PostgreSQL, then publish each chunk to Kafka for async indexing.
GET  /health   Liveness probe.
"""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, UploadFile

from ingestion.chunker import chunk_text
from ingestion.parser import extract_text
from ingestion.producer import KafkaProducer
from shared.config import settings
from shared.db import close_pool, get_pool
from shared.models import DocumentChunk, UploadResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_producer: KafkaProducer | None = None

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _producer
    _producer = KafkaProducer()
    await get_pool()
    logger.info("Ingestion service ready")
    yield
    if _producer:
        _producer.close()
    await close_pool()
    logger.info("Ingestion service shut down")


app = FastAPI(title="RAG Ingestion Service", version="1.0.0", lifespan=lifespan)


@app.post("/upload", response_model=UploadResponse, status_code=200)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """
    Ingest a PDF or TXT document.

    1. Validate file type.
    2. Extract text with PyMuPDF or plain decoding.
    3. Chunk text using a sliding-window strategy.
    4. Persist document + chunk metadata to PostgreSQL.
    5. Publish each chunk to Kafka for async embedding & indexing.

    Returns an UploadResponse with doc_id and chunk count.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    file_bytes = await file.read()

    try:
        raw_text = extract_text(file_bytes, file.filename)
    except Exception as exc:
        logger.error("Text extraction failed for %s: %s", file.filename, exc)
        raise HTTPException(
            status_code=422, detail=f"Could not extract text: {exc}"
        ) from exc

    if not raw_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No text could be extracted from the uploaded file.",
        )

    chunks_text = chunk_text(raw_text, settings.chunk_size, settings.chunk_overlap)
    if not chunks_text:
        raise HTTPException(status_code=422, detail="Document produced zero usable chunks.")

    doc_id = str(uuid.uuid4())
    pool = await get_pool()

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO documents (doc_id, filename, total_chunks, status)
                VALUES ($1, $2, $3, 'processing')
                """,
                doc_id,
                file.filename,
                len(chunks_text),
            )
            chunk_objects: list[DocumentChunk] = []
            for idx, content in enumerate(chunks_text):
                chunk_id = str(uuid.uuid4())
                await conn.execute(
                    """
                    INSERT INTO chunks (chunk_id, doc_id, content, chunk_index)
                    VALUES ($1, $2, $3, $4)
                    """,
                    chunk_id,
                    doc_id,
                    content,
                    idx,
                )
                chunk_objects.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        filename=file.filename,
                        content=content,
                        chunk_index=idx,
                        total_chunks=len(chunks_text),
                    )
                )

    # Publish to Kafka (non-blocking from the client's perspective)
    if _producer:
        _producer.produce_chunks(doc_id, file.filename, chunk_objects)
    else:
        logger.error("Kafka producer not initialised — chunks will not be indexed.")

    logger.info(
        "Ingested doc_id=%s filename=%s chunks=%d",
        doc_id,
        file.filename,
        len(chunks_text),
    )
    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunks_created=len(chunks_text),
        status="processing",
    )


@app.get("/health")
async def health() -> dict:
    """Liveness probe."""
    return {"status": "ok", "service": "ingestion"}
