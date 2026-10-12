# API + static frontend. Hugging Face Docker Spaces expect UID 1000 and port 7860.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    DR_MODEL_DIR=/app/models \
    OMP_NUM_THREADS=1

# libgomp1: OpenMP runtime needed by LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 user
WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY --chown=user:user configs/ configs/
COPY --chown=user:user src/ src/
COPY --chown=user:user frontend/ frontend/
# models/ may be absent in a fresh clone (bundle is git-ignored): the wildcard tolerates that,
# and the API then starts in not-ready mode. docker-compose mounts ./models instead.
RUN mkdir -p models && chown user:user models
COPY --chown=user:user models* models/

USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health/live', timeout=3)"
CMD ["uvicorn", "diabetes_risk.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
