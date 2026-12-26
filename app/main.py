"""DSPy SME Expert API — FastAPI entrypoint.

Wires up the lifespan-managed ``ExpertService``, configures DSPy globals (LM,
async workers, optional MLflow autolog), and mounts the API routers behind
standard middleware (CORS, structured logging) with rate limiting and per-route
authorization dependencies (see ``app/auth.py``).
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    generate_latest,
    multiprocess,
)
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException

from app.api.endpoints import api_router
from app.api.endpoints.openai_compat import openai_error
from app.api.endpoints.openai_compat import router as openai_router
from app.bootstrap import register_experts
from app.config import LogFormat, settings
from app.core.exceptions import http_exception_handler, validation_exception_handler
from app.database import engine, init_db
from app.limiter import limiter, rate_limit_switch
from app.llm import configure_dspy
from app.middleware import LoggingMiddleware, setup_cors, setup_error_handling
from app.observability import configure_logging
from app.schemas.response import (
    HealthCheckResponse,
    LivenessResponse,
    ReadinessResponse,
    RootInfoResponse,
)
from app.services.expert_service import ExpertService

configure_logging(
    level=getattr(logging, settings.LOG_LEVEL.value, logging.INFO),
    json_format=settings.LOG_FORMAT is LogFormat.JSON,
)
logger = logging.getLogger(__name__)

expert_service: ExpertService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize / tear down the expert service and DSPy."""
    global expert_service  # noqa: PLW0603 — module-level singleton wired in lifespan
    logger.info("app.startup")

    # No migration tool is wired in, so create_all is the schema source. It only
    # creates missing tables; add Alembic before changing an existing one.
    await run_in_threadpool(init_db)
    configure_dspy()

    expert_service = ExpertService()
    await register_experts(expert_service)
    await expert_service.initialize()
    logger.info("app.startup.completed")

    try:
        yield
    finally:
        logger.info("app.shutdown")
        if expert_service is not None:
            await expert_service.cleanup()
            expert_service = None


# ---------------------------------------------------------------------------
# App + middleware
# ---------------------------------------------------------------------------

app = FastAPI(
    title=settings.APP_NAME,
    description=settings.DESCRIPTION,
    version=settings.API_VERSION,
    docs_url=settings.DOCS_URL,
    redoc_url=settings.REDOC_URL,
    openapi_url=settings.OPENAPI_URL,
    lifespan=lifespan,
)

app.state.limiter = limiter

setup_cors(app)
setup_error_handling(app)


def _is_openai_path(request: Request) -> bool:
    return request.url.path.startswith("/v1/")


async def _rate_limited(request: Request, exc: Exception) -> Response:
    """429 handler. ``/v1`` clients get the OpenAI error shape and a Retry-After."""
    assert isinstance(exc, RateLimitExceeded)
    if not _is_openai_path(request):
        response: Response = _rate_limit_exceeded_handler(request, exc)
        return response
    try:
        retry_after = str(int(exc.limit.limit.get_expiry()))
    except Exception:
        retry_after = "60"
    return openai_error(
        429,
        f"Rate limit exceeded: {exc.detail}",
        "rate_limit_exceeded",
        kind="rate_limit_error",
        headers={"Retry-After": retry_after},
    )


async def _invalid_request(request: Request, exc: Exception) -> Response:
    """Body-validation handler. ``/v1`` clients get the OpenAI error shape."""
    if not _is_openai_path(request) or not isinstance(exc, RequestValidationError):
        return await validation_exception_handler(request, exc)
    first = exc.errors()[0] if exc.errors() else {}
    where = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    message = f"{where}: {first.get('msg', 'invalid request')}" if where else "Invalid request."
    return openai_error(400, message, "invalid_request")


async def _http_error(request: Request, exc: Exception) -> Response:
    """``HTTPException`` handler. ``/v1`` clients get the OpenAI error shape."""
    if not _is_openai_path(request) or not isinstance(exc, HTTPException):
        return await http_exception_handler(request, exc)
    kind = "server_error" if exc.status_code >= 500 else "invalid_request_error"
    return openai_error(
        exc.status_code,
        str(exc.detail),
        f"http_{exc.status_code}",
        kind="authentication_error" if exc.status_code == 401 else kind,
        headers=dict(exc.headers or {}),
    )


app.add_exception_handler(HTTPException, _http_error)
app.add_exception_handler(RateLimitExceeded, _rate_limited)
app.add_exception_handler(RequestValidationError, _invalid_request)
# Authorization is enforced per-route via Depends(require_role(...)), not here —
# see app/auth.py. (No AuthzMiddleware: path-prefix matching is bypass-prone.)
app.middleware("http")(LoggingMiddleware())
# Registered last so it runs first: the flag is applied before the route's
# limiter dependency reads ``limiter.enabled``.
app.middleware("http")(rate_limit_switch)

app.include_router(api_router, prefix=settings.API_PREFIX)
# OpenAI-compatible surface at the conventional /v1 root (base_url=http://host/v1).
app.include_router(openai_router, prefix="/v1")


# ---------------------------------------------------------------------------
# Health & ops endpoints
# ---------------------------------------------------------------------------


def _check_database() -> dict[str, Any]:
    from sqlalchemy import text

    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "ok"}


def _check_redis() -> dict[str, Any]:
    if not settings.REDIS_URL:
        return {"status": "skipped", "reason": "REDIS_URL not configured"}
    import redis

    with redis.from_url(settings.REDIS_URL, socket_connect_timeout=2, socket_timeout=2) as client:
        client.ping()
    return {"status": "ok"}


def _check_experts() -> dict[str, Any]:
    if expert_service is None:
        return {"status": "error", "reason": "service not initialized"}
    experts = expert_service._experts.values()
    failed = sorted(e.name for e in experts if not e.initialized)
    count = len(experts) - len(failed)
    report: dict[str, Any] = {"status": "ok" if count else "error", "count": count}
    if failed:
        report["failed"] = failed
    return report


@app.get("/", include_in_schema=False, response_model=RootInfoResponse)
async def root() -> RootInfoResponse:
    return RootInfoResponse(
        name=settings.APP_NAME,
        version=settings.API_VERSION,
        environment=settings.ENVIRONMENT.value,
        docs=settings.DOCS_URL,
    )


@app.get("/health", response_model=HealthCheckResponse)
@limiter.limit("60/minute")
async def health(request: Request) -> HealthCheckResponse:
    return HealthCheckResponse(version=settings.API_VERSION)


@app.get("/health/live", response_model=LivenessResponse)
async def liveness() -> LivenessResponse:
    return LivenessResponse(service=settings.APP_NAME)


@app.get("/health/ready", response_model=ReadinessResponse)
def readiness() -> JSONResponse:
    """Dependency checks. Not ``async``: they block, so they belong in the threadpool.

    Redis alone being down reports ``degraded`` but stays 200: the rate limiter
    falls back to per-process counting, so the instance can still serve.
    """
    checks: dict[str, Any] = {}
    failures: set[str] = set()
    for name, fn in (
        ("database", _check_database),
        ("redis", _check_redis),
        ("experts", _check_experts),
    ):
        try:
            checks[name] = fn()
            if checks[name].get("status") == "error":
                failures.add(name)
        except Exception as exc:
            # Public endpoint: driver messages can include hosts and user names.
            logger.exception("readiness.check_failed", extra={"check": name})
            failures.add(name)
            checks[name] = {"status": "error", "error": type(exc).__name__}

    body = ReadinessResponse(
        status="ok" if not failures else "degraded",
        checks=checks,
    )
    ready = not failures - {"redis"}
    code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(content=body.model_dump(mode="json"), status_code=code)


@app.get("/metrics", include_in_schema=False)
def metrics() -> PlainTextResponse:
    """Prometheus scrape endpoint.

    With several workers a scrape reaches only one of them. Setting
    ``PROMETHEUS_MULTIPROC_DIR`` (the production image does) makes the workers
    share their samples through files, and this reports the total.
    """
    registry = REGISTRY
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
    return PlainTextResponse(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD and not settings.is_production,
        log_level=settings.LOG_LEVEL.value.lower(),
        workers=settings.API_WORKERS,
    )
