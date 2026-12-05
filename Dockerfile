FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    EVIDENCE_PATH=/evidence \
    MODEL_DIR=/evidence/models

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY fixtures/nvda.csv /data/nvda.csv
COPY bootstrap_models/ /app/bootstrap_models/

RUN chmod +x /app/scripts/docker-entrypoint.sh \
    && mkdir -p /evidence /tmp/evidence \
    && chmod -R 777 /evidence /tmp/evidence

EXPOSE 8000

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
CMD ["sh", "-c", "exec uvicorn nvda_ml.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
