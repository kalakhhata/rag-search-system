FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# shared layer
COPY shared/ ./shared/

# indexing layer (retriever imports FAISSStore, BM25Store, Embedder)
COPY indexing/ ./indexing/

COPY query/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY query/ ./query/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# faiss_data volume mounted at /data (shared with indexing worker)
VOLUME ["/data"]

EXPOSE 8002
CMD ["uvicorn", "query.main:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "2"]
