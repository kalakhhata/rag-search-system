"""
Kafka producer for the ingestion service.

Serialises DocumentChunk objects to JSON and publishes them to
KAFKA_TOPIC_CHUNKS.  Includes retry with exponential back-off on
BufferError (Kafka local queue full).
"""

from __future__ import annotations

import logging
import time

from confluent_kafka import Producer

from shared.config import settings
from shared.models import DocumentChunk

logger = logging.getLogger(__name__)


class KafkaProducer:
    """Thin wrapper around confluent_kafka.Producer with retry logic."""

    def __init__(self) -> None:
        self._producer = Producer(
            {
                "bootstrap.servers": settings.kafka_bootstrap_servers,
                "retries": 5,
                "retry.backoff.ms": 500,
                "linger.ms": 5,
                "acks": "all",
            }
        )
        logger.info(
            "KafkaProducer initialised — brokers: %s",
            settings.kafka_bootstrap_servers,
        )

    # ── delivery callback ─────────────────────────────────────────────────────

    def _on_delivery(self, err: Exception | None, msg: object) -> None:  # type: ignore[type-arg]
        if err:
            logger.error("Kafka delivery failed: %s", err)
        else:
            logger.debug("Delivered to %s [%s]", msg.topic(), msg.partition())  # type: ignore[union-attr]

    # ── public API ────────────────────────────────────────────────────────────

    def produce_chunks(
        self,
        doc_id: str,
        filename: str,
        chunks: list[DocumentChunk],
    ) -> None:
        """
        Publish each chunk as a JSON message to the chunks topic.

        Args:
            doc_id:   Document identifier (used as Kafka message key).
            filename: Original filename (for logging only).
            chunks:   List of DocumentChunk objects to publish.
        """
        max_retries = 5
        for chunk in chunks:
            payload = chunk.model_dump_json()
            for attempt in range(max_retries):
                try:
                    self._producer.produce(
                        topic=settings.kafka_topic_chunks,
                        key=doc_id,
                        value=payload,
                        callback=self._on_delivery,
                    )
                    self._producer.poll(0)  # trigger delivery callbacks
                    break
                except BufferError:
                    wait = 0.1 * (2 ** attempt)
                    logger.warning(
                        "Kafka buffer full for chunk %s, retrying in %.2fs (attempt %d/%d)",
                        chunk.chunk_id,
                        wait,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(wait)
                    self._producer.poll(1)
            else:
                logger.error(
                    "Failed to enqueue chunk %s after %d retries",
                    chunk.chunk_id,
                    max_retries,
                )

        logger.info("Enqueued %d chunks for doc %s (%s)", len(chunks), doc_id, filename)

    def close(self) -> None:
        """Flush pending messages and release resources."""
        self._producer.flush(timeout=10)
        logger.info("KafkaProducer flushed and closed")
