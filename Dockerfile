ARG WITH_VLLM=1
FROM ghcr.io/astral-sh/uv:0.11.6 AS uv

FROM python:3.12-slim AS inference-0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/app/data/worlds
WORKDIR /app
ENV ENABLE_INFERENCE=0 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group api

FROM inference-0 AS inference-1
ENV ENABLE_INFERENCE=1
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --only-group gpu && \
    python -c "from importlib.metadata import version; version('vllm')"
# Triton и TorchInductor компилируют ядра при первом запуске модели.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
ENV CUDA_CACHE_PATH=/home/storyteller/.cache/cuda \
    TRITON_CACHE_DIR=/home/storyteller/.cache/triton

FROM inference-${WITH_VLLM} AS api
RUN useradd --create-home --uid 10001 storyteller && \
    install -d -o storyteller -g storyteller "$DATA_DIR" /home/storyteller/.cache
COPY src/ src/
COPY configs/ configs/
COPY worlds/ worlds/
USER storyteller
RUN python -c "from src.api.main import health, info; info(); assert health().worlds_available > 0"
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
