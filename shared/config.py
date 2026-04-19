"""
Centralized configuration using pydantic-settings.
All values are read from environment variables (or .env file at project root).
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── OpenAI ────────────────────────────────────────────────────────────────
    openai_api_key: str = "sk-placeholder"
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "ragdb"
    postgres_user: str = "raguser"
    postgres_password: str = "ragpassword"

    # ── Kafka ─────────────────────────────────────────────────────────────────
    kafka_bootstrap_servers: str = "kafka:9092"
    kafka_topic_chunks: str = "document-chunks"
    kafka_consumer_group: str = "indexing-group"

    # ── Redis ─────────────────────────────────────────────────────────────────
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_ttl_seconds: int = 3600

    # ── FAISS ─────────────────────────────────────────────────────────────────
    faiss_index_path: str = "/data/faiss_index"
    faiss_dim: int = 1536  # text-embedding-3-small output dimension

    # ── Search parameters ─────────────────────────────────────────────────────
    top_k_results: int = 10
    top_k_rerank: int = 3
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Downstream service URLs (used by gateway) ─────────────────────────────
    ingestion_service_url: str = "http://ingestion:8001"
    query_service_url: str = "http://query:8002"


settings = Settings()
