# GPU-capable image: start from NVIDIA's CUDA runtime so torch can
# see the GPU when the container is run with --gpus all. On a
# CPU-only host the same image still runs — the service falls back
# to CPU inference (slow) or the labelled mock if the model can't load.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

WORKDIR /app
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
