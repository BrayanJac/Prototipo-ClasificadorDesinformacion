# =============================================================================
# Imagen del backend (FastAPI + pipeline multimodal).
#
# Contexto de build: la raiz del repositorio.
#   docker build -f backend/Dockerfile -t disinfo-backend .
#
# CPU por defecto. Para GPU usa docker-compose.gpu.yml (`gpus: all`).
# Los wheels de PyTorch publicados en PyPI incluyen soporte CUDA; para fijar
# una version CUDA concreta, ajusta la instalacion de torch en este archivo.
# =============================================================================
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DISINFO_PROJECT_ROOT=/app \
    DATA_DIR=/app/data \
    CACHE_DIR=/app/data/cache \
    OUTPUT_DIR=/app/data/outputs \
    UPLOADS_DIR=/app/data/uploads \
    MODELS_DIR=/app/models \
    PYTHONPATH=/app/backend

# ffmpeg/ffprobe para audio y video; libsndfile1 para lectura de audio.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        libgl1 \
        libglib2.0-0 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

COPY backend ./backend
COPY config ./config
COPY .env.example ./.env.example

RUN mkdir -p /app/data/samples /app/data/cache /app/data/outputs /app/data/uploads /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=5 \
    CMD curl -fsS http://localhost:8000/api/health >/dev/null || exit 1

# Un solo worker: evita cargar dos veces los modelos multimodales en memoria/GPU.
# El servicio `cli` de Compose sobreescribe el entrypoint.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
