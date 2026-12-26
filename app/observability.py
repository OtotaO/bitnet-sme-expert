"""Observability primitives: structured logging, request context, and Prometheus metrics."""

from __future__ import annotations

import contextvars
import json
import logging
from datetime import UTC, datetime
from typing import Any, ClassVar

from prometheus_client import Counter, Histogram

_request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


REQUEST_LATENCY_SECONDS = Histogram(
    "http_request_latency_seconds",
    "HTTP request latency in seconds",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_ERRORS_TOTAL = Counter(
    "http_request_errors_total",
    "Total HTTP requests resulting in server errors",
    ["method", "path", "status_code"],
)

DOMAIN_REQUESTS_TOTAL = Counter(
    "domain_requests_total",
    "Total domain-level expert requests",
    ["domain", "status"],
)


class JsonLogFormatter(logging.Formatter):
    """Simple JSON formatter for structured logs."""

    RESERVED_FIELDS: ClassVar[set[str]] = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": get_request_id(),
        }

        for key, value in record.__dict__.items():
            if key not in self.RESERVED_FIELDS and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


class RequestIdFilter(logging.Filter):
    """Expose the current request id to the plain-text format."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()
        return True


TEXT_FORMAT = "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"


def configure_logging(level: int = logging.INFO, *, json_format: bool = True) -> None:
    """Send root logging to stderr as JSON lines, or as plain text."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    handler = logging.StreamHandler()
    if json_format:
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.addFilter(RequestIdFilter())
        handler.setFormatter(logging.Formatter(TEXT_FORMAT))

    root_logger.handlers.clear()
    root_logger.addHandler(handler)


def set_request_id(request_id: str) -> contextvars.Token[str]:
    """Set request id in context and return token for reset."""
    return _request_id_ctx.set(request_id)


def reset_request_id(token: contextvars.Token[str]) -> None:
    """Reset request id context variable."""
    _request_id_ctx.reset(token)


def get_request_id() -> str:
    """Return current request id from context."""
    return _request_id_ctx.get()


_KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
UNMATCHED_ROUTE = "unmatched"


def observe_http_request(method: str, path: str, status_code: int, elapsed_s: float) -> None:
    """Record HTTP request metrics.

    ``path`` must be a route *template* (or ``UNMATCHED_ROUTE``), never the raw
    URL: each distinct label value is a time series kept forever, so a client
    probing random paths would otherwise grow memory without bound.
    """
    status_label = str(status_code)
    if method not in _KNOWN_METHODS:
        method = "OTHER"
    REQUEST_LATENCY_SECONDS.labels(method=method, path=path, status_code=status_label).observe(
        elapsed_s
    )
    HTTP_REQUEST_TOTAL.labels(method=method, path=path, status_code=status_label).inc()
    if status_code >= 500:
        HTTP_REQUEST_ERRORS_TOTAL.labels(method=method, path=path, status_code=status_label).inc()


def record_domain_outcome(domain: str, success: bool) -> None:
    """Record per-domain request outcomes."""
    DOMAIN_REQUESTS_TOTAL.labels(domain=domain, status="success" if success else "error").inc()
