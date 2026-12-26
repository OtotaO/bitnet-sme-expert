"""Logging middleware for FastAPI with request IDs and metrics."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from ..observability import (
    UNMATCHED_ROUTE,
    observe_http_request,
    reset_request_id,
    set_request_id,
)

logger = logging.getLogger(__name__)

# A caller-supplied id is logged, stored with feedback (64-character column) and
# echoed back, so only a short plain token is accepted.
_REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,64}")


def _request_id(request: Request) -> str:
    supplied = request.headers.get("X-Request-ID", "")
    return supplied if _REQUEST_ID.fullmatch(supplied) else str(uuid.uuid4())


def _route_template(request: Request) -> str:
    """The matched route's path template; the router stores it during the call."""
    return getattr(request.scope.get("route"), "path", None) or UNMATCHED_ROUTE


class LoggingMiddleware:
    """Middleware for structured request/response logging and metrics."""

    async def __call__(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Log request lifecycle and capture request metrics."""
        request_id = _request_id(request)
        token = set_request_id(request_id)
        start = time.perf_counter()
        fields = {"request_id": request_id, "method": request.method, "path": request.url.path}
        logger.info(
            "request.received",
            extra={**fields, "client_host": request.client.host if request.client else "unknown"},
        )
        try:
            response = await call_next(request)
            elapsed_s = time.perf_counter() - start
            observe_http_request(
                request.method, _route_template(request), response.status_code, elapsed_s
            )
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Response-Time"] = f"{elapsed_s * 1000:.2f}ms"
            logger.info(
                "request.completed",
                extra={
                    **fields,
                    "status_code": response.status_code,
                    "elapsed_ms": round(elapsed_s * 1000, 2),
                },
            )
            return response
        except Exception:
            elapsed_s = time.perf_counter() - start
            observe_http_request(request.method, _route_template(request), 500, elapsed_s)
            logger.exception(
                "request.failed", extra={**fields, "elapsed_ms": round(elapsed_s * 1000, 2)}
            )
            raise
        finally:
            reset_request_id(token)
