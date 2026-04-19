FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY shared/ ./shared/
COPY indexing/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY indexing/ ./indexing/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# faiss_data volume is mounted at /data
VOLUME ["/data"]

CMD ["python", "-m", "indexing.main"]
