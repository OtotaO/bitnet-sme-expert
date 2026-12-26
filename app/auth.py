"""Dependency-based authentication & authorization (PyJWT).

Replaces the old path-string ``AuthzMiddleware``. Authorization now attaches to
resolved FastAPI routes via ``Depends(require_role(...))``, which is immune to
the trailing-slash and route-ordering bypasses that prefix matching suffers
(and which removes the dead ``/api/v1/train`` entry the middleware carried).

JWT validation is hardened: the algorithm is pinned to a single value, ``exp``
is required (a token with no expiry is rejected), and a small leeway absorbs
clock skew.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import jwt
from fastapi import Depends, HTTPException, Request, status

from .config import settings

_BEARER = {"WWW-Authenticate": "Bearer"}


def _auth_enforced() -> bool:
    """Whether role checks apply (see ``Settings.auth_enforced``).

    Local development and tests may run without tokens; staging and production
    never do, whatever ``ENABLE_AUTHENTICATION`` says.
    """
    return settings.auth_enforced


def _decode(token: str) -> dict[str, Any]:
    claims: dict[str, Any] = jwt.decode(
        token,
        settings.JWT_SECRET_KEY,
        algorithms=[settings.JWT_ALGORITHM],  # pinned — never read alg from the token
        leeway=30,  # seconds, for clock skew
        options={"require": ["exp"], "verify_signature": True, "verify_exp": True},
    )
    return claims


async def get_current_claims(request: Request) -> dict[str, Any]:
    """Validate the bearer token and return its claims (or a dev-bypass admin)."""
    if not _auth_enforced():
        return {"sub": "dev-bypass", "role": "admin"}
    return _bearer_claims(request)


def _bearer_claims(request: Request) -> dict[str, Any]:
    """Claims of the request's bearer token; 401 if it is missing or invalid."""
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token", headers=_BEARER)
    token = header.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token", headers=_BEARER)
    try:
        return _decode(token)
    except jwt.PyJWTError:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Invalid authentication token", headers=_BEARER
        ) from None


def claim_roles(claims: dict[str, Any]) -> set[str]:
    """Collect roles from a ``role`` string and/or a ``roles`` list claim."""
    roles: set[str] = set()
    role = claims.get("role")
    if isinstance(role, str) and role:
        roles.add(role)
    listed = claims.get("roles", [])
    if isinstance(listed, list):
        roles.update(r for r in listed if isinstance(r, str) and r)
    return roles


def require_role(*allowed: str) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Dependency factory: require any of ``allowed`` roles on the caller."""

    async def checker(claims: dict[str, Any] = Depends(get_current_claims)) -> dict[str, Any]:
        if not _auth_enforced():
            return claims
        if not claim_roles(claims).intersection(allowed):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient role for this endpoint")
        return claims

    return checker


async def require_query_access(request: Request) -> None:
    """Guard for the routes that spend provider tokens.

    Public unless ``REQUIRE_AUTH_FOR_QUERIES`` is on; then any valid token will
    do. OpenAI clients can pass the JWT as their ``api_key``.
    """
    if settings.REQUIRE_AUTH_FOR_QUERIES:
        _bearer_claims(request)
