# ── IntelliAuditor — Production Dockerfile ─────────────────────────────────
# Multi-stage build: keeps final image lean (~650 MB with Tesseract)
# Compatible with: Railway · Render · Google Cloud Run · Docker Compose

# ── Stage 1: Build ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install only build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="IntelliAuditor API"
LABEL org.opencontainers.image.description="AI-powered utility bill intelligence"

# System deps: Tesseract OCR + Poppler (for pdf2image) + libGL (OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Non-root user for security
RUN groupadd -r intelliauditor && useradd -r -g intelliauditor -d /app -s /sbin/nologin intelliauditor

# Copy application source
COPY app/ ./app/

# Ownership
RUN chown -R intelliauditor:intelliauditor /app

USER intelliauditor

# ── Runtime config ──────────────────────────────────────────────────────────
# PORT is injected by Railway / Render / Cloud Run automatically.
# Set additional env vars via platform dashboard or .env file.
ENV APP_ENV=production \
    APP_VERSION=1.0.0 \
    DEBUG=false \
    PORT=8080

EXPOSE 8080

# ── Health check ────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT:-8080}/health')" || exit 1

# ── Start command ────────────────────────────────────────────────────────────
# Reads PORT env var — set automatically by all cloud platforms.
# workers=2 is conservative for 512 MB RAM instances (Railway/Render free tier).
# Increase to 4 for ≥1 GB RAM.
CMD uvicorn app.main:app \
    --host 0.0.0.0 \
    --port ${PORT:-8080} \
    --workers 2 \
    --log-level info \
    --no-access-log \
    --proxy-headers \
    --forwarded-allow-ips "*"
