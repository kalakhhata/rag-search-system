# Enterprise AI Search System (RAG)

Production-grade Retrieval-Augmented Generation backend built on a distributed,
async microservices architecture.

---

## Architecture

```
                          ┌─────────────────────────────────────────┐
                          │              API Gateway :8000           │
                          │  POST /upload  GET /search  POST /ask    │
                          │  GET /health   GET /metrics              │
                          └────────────┬──────────┬──────────────────┘
                                       │          │
              ┌────────────────────────▼──┐   ┌───▼──────────────────────┐
              │   Ingestion Service :8001  │   │   Query Service :8002    │
              │                           │   │                          │
              │  1. Parse PDF / TXT        │   │  1. Hybrid search        │
              │  2. Chunk (sliding window) │   │     FAISS (semantic 60%) │
              │  3. Store chunks → Postgres│   │   + BM25 (keyword  40%)  │
              │  4. Publish → Kafka        │   │  2. Rerank by score      │
              └────────────┬──────────────┘   │  3. RAG → gpt-4o-mini    │
                           │                  │  4. Redis cache           │
                     ┌─────▼──────┐           └───────────┬──────────────┘
                     │   Kafka    │                        │
                     │ (async Q)  │           ┌────────────▼─────────────┐
                     └─────┬──────┘           │   Shared Storage         │
                           │                  │  ┌──────┐  ┌──────────┐  │
              ┌────────────▼──────────────┐   │  │FAISS │  │PostgreSQL│  │
              │   Indexing Worker          │   │  │index │  │metadata  │  │
              │                           │──►│  └──────┘  └──────────┘  │
              │  1. Consume chunks        │   │  ┌──────┐  ┌──────────┐  │
              │  2. Embed → OpenAI        │   │  │BM25  │  │  Redis   │  │
              │  3. Add → FAISS + BM25    │   │  │index │  │  cache   │  │
              │  4. Update doc status     │   │  └──────┘  └──────────┘  │
              └───────────────────────────┘   └──────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Docker + Docker Compose v2
- An OpenAI API key

### 1. Clone and configure

```bash
cd rag-search-system
cp .env.example .env
# Edit .env — set OPENAI_API_KEY to your real key
```

### 2. Build and start

```bash
docker-compose up --build
```

All services start in dependency order.  Wait for the gateway health check to
pass (~30–60 s on first build).

### 3. Verify everything is running

```bash
curl http://localhost:8000/health
# {"status":"ok","services":{"ingestion":"ok","query":"ok"}}
```

---

## API Reference

All endpoints are exposed through the gateway on **port 8000**.

### POST /upload

Ingest a PDF or plain-text document.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@/path/to/document.pdf"
```

**Response**

```json
{
  "doc_id": "3f2a1b...",
  "filename": "document.pdf",
  "chunks_created": 42,
  "status": "processing"
}
```

Indexing is asynchronous.  The indexing worker embeds and indexes chunks in the
background.  Query the document a few seconds after upload.

---

### GET /search

Fast hybrid search — no LLM call, low latency.

```bash
curl "http://localhost:8000/search?q=what+is+machine+learning&top_k=5"
```

**Response**

```json
[
  {
    "chunk_id": "abc123",
    "doc_id": "3f2a1b",
    "filename": "document.pdf",
    "content": "Machine learning is a subset of...",
    "score": 0.87,
    "search_type": "hybrid"
  }
]
```

---

### POST /ask

Full RAG pipeline — retrieves context, calls gpt-4o-mini, returns grounded answer.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "summarize this document", "top_k": 5, "use_cache": true}'
```

**Response**

```json
{
  "query": "summarize this document",
  "answer": "Based on the provided context, the document covers...",
  "sources": [...],
  "latency_ms": 843.2,
  "cache_hit": false
}
```

---

### GET /health

Aggregate health probe across all services.

```bash
curl http://localhost:8000/health
```

---

### GET /metrics

Rolling latency statistics (last 1 000 requests per endpoint).

```bash
curl http://localhost:8000/metrics
```

**Response**

```json
{
  "window_size": 247,
  "latency_stats": {
    "/search": {"count": 190, "p50_ms": 145, "p95_ms": 380, "p99_ms": 920, "avg_ms": 210},
    "/ask":    {"count": 57,  "p50_ms": 820, "p95_ms": 1200, "p99_ms": 1480, "avg_ms": 870}
  }
}
```

---

## Running Tests

### Unit + integration tests

```bash
# Install test deps (run once)
pip install pytest pytest-asyncio faiss-cpu rank-bm25 pydantic pydantic-settings

# Run all tests from project root
pytest tests/ -v
```

### Load tests

```bash
pip install locust

# Interactive web UI at http://localhost:8089
locust -f tests/load_test.py --host=http://localhost:8000

# Headless — 50 users, 5/s ramp, 60 s run
locust -f tests/load_test.py --host=http://localhost:8000 \
       --headless -u 50 -r 5 --run-time 60s
```

---

## Performance Targets

| Metric       | Target      | Endpoint   |
|-------------|-------------|------------|
| p50 latency | < 200 ms    | /search    |
| p99 latency | < 1 500 ms  | /search    |
| p50 latency | < 1 000 ms  | /ask       |
| p99 latency | < 3 000 ms  | /ask       |
| Throughput  | ≥ 50 RPS    | /search    |
| Cache hit   | > 60% after warm-up | /ask |

> /ask latency is dominated by the OpenAI API call (~600–1 200 ms).
> Redis cache dramatically reduces p50 for repeated queries.

---

## Project Structure

```
rag-search-system/
├── docker-compose.yml        # All services + infra
├── .env.example              # Environment variable template
├── shared/                   # Pydantic models, DB pool, config
├── ingestion/                # FastAPI: /upload  →  Kafka producer
├── indexing/                 # Kafka consumer  →  FAISS + BM25
├── query/                    # FastAPI: /search + /ask (RAG pipeline)
├── gateway/                  # FastAPI reverse proxy on :8000
├── tests/                    # pytest unit tests + Locust load test
└── scripts/init_db.sql       # PostgreSQL schema
```

---

## Azure AKS Deployment Notes

1. Push images to Azure Container Registry (ACR).
2. Create a Kubernetes `Secret` from your `.env` values.
3. Deploy PostgreSQL, Redis, and Kafka via Helm charts (Bitnami).
4. Apply `Deployment` + `Service` manifests for each microservice.
5. Share the `faiss-data` PVC between `indexing` and `query` pods using
   `ReadWriteMany` (Azure Files or NFS).
6. Expose the gateway via an `Ingress` with TLS termination.

---

## Configuration Reference

See [`.env.example`](.env.example) for full documentation of every variable.

Key tuning knobs:

| Variable          | Default | Effect                                   |
|------------------|---------|------------------------------------------|
| `CHUNK_SIZE`     | 512     | Target chars per chunk (soft limit)      |
| `CHUNK_OVERLAP`  | 64      | Context overlap between chunks           |
| `TOP_K_RESULTS`  | 10      | Candidates retrieved before reranking    |
| `TOP_K_RERANK`   | 3       | Sources passed to the LLM context        |
| `REDIS_TTL_SECONDS` | 3600 | Cache lifetime in seconds              |
