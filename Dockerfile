FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*

ARG EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache \
    DOCUMENTS_DIR=/app/documents \
    INDEX_DIR=/app/data/index \
    MODELS_CONFIG=/app/config/models.yaml \
    FRONTEND_DIR=/app/frontend/dist \
    HISTORY_DB=/app/data/history/history.db

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import os; from fastembed import TextEmbedding; TextEmbedding(model_name=os.environ['EMBEDDING_MODEL'], cache_dir='/app/.fastembed_cache')"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . && pip install --no-cache-dir "pytest>=8.0"

COPY config ./config
COPY documents ./documents
COPY eval ./eval
RUN python -m compliance_planner.cli ingest
COPY tests ./tests
COPY optimize.py ./
COPY --from=frontend /frontend/dist ./frontend/dist

EXPOSE 8000
CMD ["uvicorn", "compliance_planner.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
