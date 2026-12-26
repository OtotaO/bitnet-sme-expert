# syntax=docker/dockerfile:1.7
# Multi-stage build using uv. 2026 default for new Python projects.
ARG PYTHON_VERSION=3.12

# ---------------------------------------------------------------------------
# Stage 1: build dependencies into an isolated virtualenv
# ---------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS builder

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /app

# Cache dependencies independently of source.
# --frozen, with no fallback: an image must contain what uv.lock says or not build.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra postgres --no-install-project

COPY app ./app
# hatchling reads `readme = "README.md"` when building the project itself, so it
# must be present for the (non --no-install-project) sync below.
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra postgres

# ---------------------------------------------------------------------------
# Stage 2: runtime image
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS production

# Build-arg gate for the CodeExpert sandbox runtime.
# Set to 1 to install Deno (required by dspy.PythonInterpreter / Pyodide).
ARG INSTALL_DENO=0

ENV PATH="/opt/venv/bin:/home/appuser/.deno/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DENO_INSTALL=/home/appuser/.deno \
    DATABASE_URL=sqlite:////app/data/dspy_sme.db \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl unzip \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser pyproject.toml ./
# The only writable path under /app: the default SQLite file (mount a volume here,
# or set DATABASE_URL). Compiled programs are gitignored, so they are not in the
# image; mount them at /app/compiled.
RUN install -d -o appuser -g appuser /app/data

USER appuser
RUN if [ "$INSTALL_DENO" = "1" ]; then \
        curl -fsSL https://deno.land/install.sh | sh -s -- -y; \
    fi
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT:-8000}/health/live" || exit 1

# The metrics directory must be empty before the workers start. HOST is not read here:
# a loopback address would make the published port unreachable.
CMD ["sh", "-c", "rm -rf \"$PROMETHEUS_MULTIPROC_DIR\" && mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\" && exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers \"${WORKERS:-4}\""]

# ---------------------------------------------------------------------------
# Stage 3: development image (includes dev deps + hot reload)
# ---------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS development

ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra dev --extra postgres --no-install-project

COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
