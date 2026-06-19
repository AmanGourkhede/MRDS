# Multi-stage build for the regression detection pipeline.
#
# Stage 1 (builder): installs Python dependencies into a virtual env.
# Stage 2 (runtime): copies the venv into a slim image, no build tools.
#
# Networking note:
#   The container reaches the host machine's Ollama instance via
#   host.docker.internal (Mac/Windows) or 172.17.0.1 (Linux bridge).
#   Set OLLAMA_BASE_URL in docker-compose.yml or via --env at runtime.

# ── Stage 1: build ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps needed to build wheels (sentence-transformers needs numpy)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --upgrade pip && \
    pip install --prefix=/install -e ".[eval,reporting]" --no-warn-script-location

# ── Stage 2: runtime ──────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="model-regression-detection"
LABEL org.opencontainers.image.description="LLM eval regression pipeline"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/       ./src/
COPY prompts/   ./prompts/
COPY scripts/   ./scripts/
COPY data/golden_dataset/ ./data/golden_dataset/

# Create writable output directories
RUN mkdir -p data/runs reports

# Non-root user for security
RUN useradd -m evaluser && chown -R evaluser:evaluser /app
USER evaluser

# Environment defaults (override at runtime)
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434
ENV OLLAMA_MODEL=llama3
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

ENTRYPOINT ["python", "scripts/run_eval.py"]
CMD ["--prompt", "prompts/v1/email_classifier.yaml"]
