FROM python:3.11-slim

WORKDIR /app

# Install system deps for PyMuPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmupdf-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy shared layer first (better layer caching)
COPY shared/ ./shared/

# Install dependencies
COPY ingestion/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY ingestion/ ./ingestion/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8001
CMD ["uvicorn", "ingestion.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "2"]
