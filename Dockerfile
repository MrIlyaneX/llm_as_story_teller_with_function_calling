FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/app/data/worlds
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
ARG WITH_VLLM=0
RUN if [ "$WITH_VLLM" = "1" ]; then pip install --no-cache-dir vllm==0.34.0; fi
RUN useradd --create-home --uid 10001 storyteller && mkdir -p "$DATA_DIR" && chown storyteller "$DATA_DIR"
COPY src/ src/
COPY configs/ configs/
COPY worlds/ worlds/
USER storyteller
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
