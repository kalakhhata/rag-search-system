"""
Indexing Worker — Kafka consumer loop.

Consumes DocumentChunk messages from KAFKA_TOPIC_CHUNKS, embeds them via
OpenAI, adds vectors to FAISS, adds text to BM25, and updates the document
status in PostgreSQL once all chunks for a document have been indexed.

Run as: python -m indexing.main
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import sys
from concurrent.futures import ThreadPoolExecutor

from confluent_kafka import Consumer, KafkaError

from indexing.bm25_store import BM25Store
from indexing.embedder import OpenAIEmbedder
from indexing.faiss_store import FAISSStore
from shared.config import settings
from shared.db import close_pool, get_pool
from shared.models import DocumentChunk

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

_BATCH_SIZE = 10          # Process chunks in micro-batches
_POLL_TIMEOUT = 1.0       # Kafka poll timeout in seconds
_IDLE_FLUSH_AFTER = 5     # Flush partial batch after N idle polls
_running = True


def _handle_signal(sig: int, frame: object) -> None:
    global _running
    logger.info("Shutdown signal %d received — draining and stopping…", sig)
    _running = False


async def _process_batch(
    chunks: list[DocumentChunk],
    embedder: OpenAIEmbedder,
    faiss_store: FAISSStore,
    bm25_store: BM25Store,
    pool: object,
) -> None:
    """Embed a batch of chunks, update vector/keyword indexes, update DB status."""
    texts = [c.content for c in chunks]
    chunk_ids = [c.chunk_id for c in chunks]

    try:
        embeddings = await embedder.embed_batch(texts)
    except Exception as exc:
        logger.error("Embedding failed for batch of %d chunks: %s", len(chunks), exc)
        return

    faiss_store.add_embeddings(chunk_ids, embeddings)
    bm25_store.add_documents(chunk_ids, texts)

    # Update document status in PostgreSQL
    doc_ids = {c.doc_id for c in chunks}
    async with pool.acquire() as conn:  # type: ignore[union-attr]
        for doc_id in doc_ids:
            total = await conn.fetchval(
                "SELECT total_chunks FROM documents WHERE doc_id = $1", doc_id
            )
            indexed = await conn.fetchval(
                "SELECT COUNT(*) FROM chunks WHERE doc_id = $1", doc_id
            )
            if total is not None and indexed >= total:
                await conn.execute(
                    "UPDATE documents SET status = 'indexed' WHERE doc_id = $1",
                    doc_id,
                )
                logger.info("Document %s fully indexed (%d chunks)", doc_id, total)

    logger.info("Processed batch of %d chunks", len(chunks))


async def _consumer_loop(
    consumer: Consumer,
    embedder: OpenAIEmbedder,
    faiss_store: FAISSStore,
    bm25_store: BM25Store,
    executor: ThreadPoolExecutor,
) -> None:
    """Main async loop: poll Kafka, accumulate batches, process them."""
    pool = await get_pool()
    loop = asyncio.get_event_loop()
    batch: list[DocumentChunk] = []
    idle_polls = 0

    while _running:
        # Run blocking Kafka poll in a thread so we don't block the event loop
        msg = await loop.run_in_executor(
            executor, lambda: consumer.poll(timeout=_POLL_TIMEOUT)
        )

        if msg is None:
            idle_polls += 1
            if batch and idle_polls >= _IDLE_FLUSH_AFTER:
                await _process_batch(batch, embedder, faiss_store, bm25_store, pool)
                batch = []
                idle_polls = 0
            continue

        if msg.error():
            code = msg.error().code()
            if code == KafkaError._PARTITION_EOF:
                continue
            logger.error("Kafka error: %s", msg.error())
            continue

        idle_polls = 0
        try:
            data = json.loads(msg.value().decode("utf-8"))
            chunk = DocumentChunk(**data)
            batch.append(chunk)
            if len(batch) >= _BATCH_SIZE:
                await _process_batch(batch, embedder, faiss_store, bm25_store, pool)
                batch = []
        except Exception as exc:
            logger.error("Failed to deserialise or process message: %s", exc)

    # Drain remaining batch on shutdown
    if batch:
        logger.info("Flushing final batch of %d chunks before shutdown", len(batch))
        await _process_batch(batch, embedder, faiss_store, bm25_store, pool)

    consumer.close()
    await close_pool()
    logger.info("Indexing worker shut down cleanly")


async def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    embedder = OpenAIEmbedder()
    faiss_store = FAISSStore()
    bm25_store = BM25Store()

    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": settings.kafka_consumer_group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
            "auto.commit.interval.ms": 5000,
            "session.timeout.ms": 30000,
            "max.poll.interval.ms": 300000,
        }
    )
    consumer.subscribe([settings.kafka_topic_chunks])
    logger.info(
        "Indexing worker subscribed to topic '%s'", settings.kafka_topic_chunks
    )

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kafka-poll")
    try:
        await _consumer_loop(consumer, embedder, faiss_store, bm25_store, executor)
    finally:
        executor.shutdown(wait=False)


if __name__ == "__main__":
    asyncio.run(main())
