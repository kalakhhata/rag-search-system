"""
Locust load test for the RAG Search System gateway.

Targets:
    p50  < 200 ms
    p99  < 1500 ms
    Throughput: 50 concurrent users

Run with:
    locust -f tests/load_test.py --host=http://localhost:8000

Or headless:
    locust -f tests/load_test.py --host=http://localhost:8000 \
           --headless -u 50 -r 5 --run-time 60s
"""

from __future__ import annotations

import random

from locust import HttpUser, between, events, task

# ── sample data ───────────────────────────────────────────────────────────────

_QUERIES = [
    "What is machine learning?",
    "Explain neural networks and deep learning",
    "How does retrieval augmented generation work?",
    "What are transformer models in NLP?",
    "Describe the system architecture",
    "How is text chunked for vector search?",
    "What embedding model is used for semantic search?",
    "Explain vector similarity search with FAISS",
    "How does BM25 keyword ranking work?",
    "What is the purpose of Redis caching in this system?",
    "How does Kafka enable async document ingestion?",
    "What is the difference between semantic and keyword search?",
    "Explain hybrid search score fusion",
    "How are documents stored in PostgreSQL?",
    "What is the chunking overlap and why does it matter?",
    "How do I upload a PDF document?",
    "What LLM is used for answer generation?",
    "What are the latency targets for this system?",
    "How does the API gateway route requests?",
    "What happens after a document is uploaded?",
]

_SAMPLE_DOCUMENT = (
    "Artificial intelligence and machine learning are transforming industries "
    "worldwide. Neural networks, inspired by biological neurons, form the "
    "backbone of modern deep learning systems. Large language models like GPT "
    "leverage transformer architectures with self-attention mechanisms to "
    "process and generate human-like text.\n\n"
    "Retrieval-Augmented Generation (RAG) combines the strengths of retrieval "
    "systems with generative language models. First, relevant documents are "
    "retrieved using both semantic vector search (FAISS) and keyword search "
    "(BM25). These results are then fused using a weighted hybrid score before "
    "being passed as context to the LLM, which generates a grounded answer.\n\n"
    "Vector databases store high-dimensional embeddings that represent the "
    "semantic meaning of text chunks. FAISS (Facebook AI Similarity Search) "
    "enables efficient nearest-neighbour search over millions of vectors. "
    "BM25 (Best Match 25) is a probabilistic ranking algorithm based on term "
    "frequency and inverse document frequency.\n\n"
    "Redis is an in-memory key-value store used to cache frequent query results, "
    "reducing latency for repeated questions. Apache Kafka is a distributed "
    "event streaming platform that decouples document ingestion from the "
    "indexing pipeline, enabling asynchronous and scalable processing.\n\n"
    "PostgreSQL stores document and chunk metadata, enabling provenance "
    "tracking and query logging. The system is containerised with Docker and "
    "orchestrated with Docker Compose for local development, with Kubernetes "
    "manifests provided for production deployment on Azure AKS.\n\n"
) * 4  # ~2 000 chars — realistic small document


# ── Locust user ───────────────────────────────────────────────────────────────

class SearchUser(HttpUser):
    """
    Simulates a user who:
    1. Uploads a sample document on start.
    2. Issues search queries (weight 3).
    3. Issues ask (RAG) queries (weight 1).

    Target: p50 < 200 ms, p99 < 1500 ms at 50 concurrent users.
    """

    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        """Upload a sample text document before running tasks."""
        files = {
            "file": (
                "load_test_sample.txt",
                _SAMPLE_DOCUMENT.encode("utf-8"),
                "text/plain",
            )
        }
        with self.client.post(
            "/upload",
            files=files,
            name="[setup] POST /upload",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                resp.success()
            else:
                resp.failure(
                    f"Upload failed on start: HTTP {resp.status_code} — {resp.text[:200]}"
                )

    @task(3)
    def search_task(self) -> None:
        """GET /search — semantic + keyword hybrid search (no LLM call)."""
        query = random.choice(_QUERIES)
        with self.client.get(
            "/search",
            params={"q": query, "top_k": 5},
            name="GET /search",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    resp.success()
                else:
                    resp.failure(f"Unexpected response shape: {str(data)[:100]}")
            else:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")

    @task(1)
    def ask_task(self) -> None:
        """POST /ask — full RAG pipeline including LLM generation."""
        query = random.choice(_QUERIES)
        with self.client.post(
            "/ask",
            json={"query": query, "top_k": 5, "use_cache": True},
            name="POST /ask",
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                data = resp.json()
                if "answer" in data and "sources" in data:
                    resp.success()
                else:
                    resp.failure(f"Missing fields in response: {str(data)[:100]}")
            else:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")


# ── custom event: print p50 / p99 summary on test stop ───────────────────────

@events.quitting.add_listener
def _print_summary(environment: object, **kwargs: object) -> None:  # type: ignore[type-arg]
    stats = environment.runner.stats  # type: ignore[union-attr]
    print("\n── Load Test Summary ─────────────────────────────────────────")
    for name, entry in stats.entries.items():
        p50 = entry.get_response_time_percentile(0.5)
        p99 = entry.get_response_time_percentile(0.99)
        print(
            f"  {name[1]:30s}  p50={p50:6.0f}ms  p99={p99:6.0f}ms  "
            f"rps={entry.current_rps:.1f}  fail={entry.num_failures}"
        )
    print("─" * 65)
