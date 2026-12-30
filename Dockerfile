# syntax=docker/dockerfile:1.7
# FinOps Agentic Platform API and guided web UI image. Voice remains a local
# Windows client: no microphone, speaker or audio device is exposed here.
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    FINOPS_ROOT=/app \
    FINOPS_HARNESS_MODE=live \
    FINOPS_AUTH_MODE=none \
    FINOPS_METRICS_ENABLED=true \
    FINOPS_OTEL_ENABLED=true

RUN groupadd --system --gid 10001 finops \
    && useradd --system --uid 10001 --gid finops --create-home --shell /usr/sbin/nologin finops \
    && mkdir -p /app/models /app/outputs /cache/huggingface \
    && chown -R finops:finops /app /cache/huggingface

WORKDIR /app

COPY requirements-api.txt ./
# CPU-only wheels keep the inference image smaller than the default CUDA build.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && g++ --version && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" \
    && pip install --no-cache-dir -r requirements-api.txt

# .dockerignore excludes .env*, local models, outputs, tests and virtualenvs.
COPY --chown=finops:finops . .

USER 10001:10001

EXPOSE 8000
STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3).status == 200 else 1)"]

# One worker: sessions and the shared inference model live in process memory.
CMD ["uvicorn", "finops_web.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
