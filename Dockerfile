# =============================================================================
# Imagen del prototipo de clasificacion de desinformacion audiovisual.
#
# Construccion por defecto (CPU/GPU segun el host de Docker):
#   docker build -t disinfo-classifier .
#
# Por defecto la imagen funciona en CPU. Para GPU se necesita NVIDIA Container
# Toolkit en el host y el override docker-compose.gpu.yml (que aplica
# `gpus: all`). Los wheels de PyTorch para Linux publicados en PyPI incluyen
# soporte CUDA; para fijar una version CUDA concreta, cambia la instalacion de
# torch en este Dockerfile.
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
    PYTHONPATH=/app/src

# ffmpeg/ffprobe para audio y libsndfile1 para lectura de audio.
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

COPY requirements.txt README.md ./
COPY src ./src
COPY config ./config
COPY tests ./tests
COPY .env.example ./.env.example

RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

RUN mkdir -p /app/data/samples /app/data/cache /app/data/outputs /app/data/uploads /app/models

EXPOSE 8501

# El comando por defecto verifica el entorno. Ejemplos:
#   docker compose run --rm cli analyze /app/data/samples/video.mp4 --mode both
#   docker compose run --rm cli batch /app/data/samples --recursive
ENTRYPOINT ["python", "-m", "app.cli"]
CMD ["doctor"]
