-- RAG Search System — PostgreSQL schema initialisation
-- Executed automatically by the postgres Docker container on first start.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── documents ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS documents (
    doc_id      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    filename    VARCHAR(512)  NOT NULL,
    total_chunks INTEGER      NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    status      VARCHAR(50)  NOT NULL DEFAULT 'processing'
                             CHECK (status IN ('processing', 'indexed', 'failed'))
);

-- ── chunks ────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    doc_id      UUID         NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    content     TEXT         NOT NULL,
    chunk_index INTEGER      NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id      ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_index   ON chunks(doc_id, chunk_index);

-- ── query_log ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS query_log (
    id          SERIAL PRIMARY KEY,
    query_text  TEXT        NOT NULL,
    latency_ms  FLOAT       NOT NULL,
    cache_hit   BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_log_created ON query_log(created_at DESC);
