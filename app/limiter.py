"""Shared SlowAPI limiter.

Defined in its own module (not in ``main.py``) so routers can apply
``@limiter.limit(...)`` to their endpoints without importing ``main`` — which
would be circular, since ``main`` imports the routers. ``main`` attaches this
instance to ``app.state.limiter`` and registers the 429 handler.

``ENABLE_RATE_LIMITING`` is applied on each request (see
:func:`rate_limit_switch`), not at import. The limit string is a callable for
the same reason: tests and env changes must see the current ``RATE_LIMIT``.

Counts live in Redis when ``REDIS_URL`` is set, so the limit holds across
workers and replicas. Without it each worker process counts on its own, and N
workers admit up to N times the limit. If Redis stops answering, SlowAPI falls
back to per-process counting rather than failing requests or lifting the limit.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Request, Response
from slowapi import Limiter
from slowapi.util import get_remote_address

from .config import settings


def rate_limit_string() -> str:
    """The current ``RATE_LIMIT`` (for example ``100/minute``)."""
    return settings.RATE_LIMIT


_REDIS_TIMEOUTS: dict[str, Any] = {"socket_connect_timeout": 1, "socket_timeout": 1}

# No default_limits. SlowAPI applies those only through SlowAPIMiddleware,
# which this app does not mount. A limit exists only on a route that carries
# @limiter.limit (the paid routes use rate_limit_string; /health is 60/minute).
limiter = Limiter(
    key_func=get_remote_address,
    enabled=settings.ENABLE_RATE_LIMITING,
    storage_uri=settings.REDIS_URL or "memory://",
    # Short timeouts: this runs inside the request.
    storage_options=_REDIS_TIMEOUTS if settings.REDIS_URL else {},
    in_memory_fallback_enabled=bool(settings.REDIS_URL),
)


async def rate_limit_switch(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Turn the limiter on or off from ``settings.ENABLE_RATE_LIMITING``."""
    limiter.enabled = settings.ENABLE_RATE_LIMITING
    return await call_next(request)
