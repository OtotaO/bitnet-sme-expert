"""Tests for dependency-based auth (app/auth.py) — no network, no LM."""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app import auth
from app.config import settings


def _request(headers: dict[str, str] | None = None) -> Request:
    raw = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    return Request({"type": "http", "method": "GET", "path": "/", "headers": raw})


def _token(claims: dict, *, exp_in: int | None = 60) -> str:
    payload = dict(claims)
    if exp_in is not None:
        payload["exp"] = int(time.time()) + exp_in
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def test_claim_roles_extraction() -> None:
    assert auth.claim_roles({"role": "admin"}) == {"admin"}
    assert auth.claim_roles({"roles": ["a", "b", ""]}) == {"a", "b"}
    assert auth.claim_roles({"role": "x", "roles": ["y"]}) == {"x", "y"}
    assert auth.claim_roles({}) == set()


def test_decode_requires_exp() -> None:
    # A token with no expiry must be rejected (options={"require": ["exp"]}).
    no_exp = _token({"role": "admin"}, exp_in=None)
    with pytest.raises(jwt.exceptions.MissingRequiredClaimError):
        auth._decode(no_exp)


def test_decode_pins_algorithm() -> None:
    good = _token({"role": "admin"})
    assert auth._decode(good)["role"] == "admin"


async def test_dev_bypass_returns_admin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", False)
    monkeypatch.setattr(type(settings), "is_production", property(lambda self: False))
    claims = await auth.get_current_claims(_request())
    assert "admin" in auth.claim_roles(claims)


async def test_enforced_missing_token_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", True)
    with pytest.raises(HTTPException) as exc:
        await auth.get_current_claims(_request())
    assert exc.value.status_code == 401


async def test_enforced_valid_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", True)
    req = _request({"Authorization": f"Bearer {_token({'role': 'operator'})}"})
    claims = await auth.get_current_claims(req)
    assert claims["role"] == "operator"


async def test_require_role_rejects_wrong_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", True)
    checker = auth.require_role("admin")
    with pytest.raises(HTTPException) as exc:
        await checker(claims={"role": "operator"})
    assert exc.value.status_code == 403


async def test_require_role_allows_right_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", True)
    checker = auth.require_role("admin", "operator")
    claims = await checker(claims={"roles": ["operator"]})
    assert claims["roles"] == ["operator"]


def test_production_enforces_auth_even_when_the_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", False)
    monkeypatch.setattr(type(settings), "is_production", property(lambda self: True))
    assert auth._auth_enforced() is True


def test_protected_routes_return_401_and_403(client, monkeypatch: pytest.MonkeyPatch) -> None:
    """Auth is a route dependency: missing and wrong-role callers never reach the handler."""
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", True)
    monkeypatch.setattr("app.api.endpoints.fine_tuning._run_training_job", lambda *_a, **_k: None)
    body = {"dataset_path": "data.jsonl"}

    assert client.post("/api/v1/fine-tune", json=body).status_code == 401
    assert client.get("/api/v1/training/jobs").status_code == 401
    # Auth runs before the lookup, so a missing job is 401 rather than 404.
    assert client.get("/api/v1/training/status/missing").status_code == 401
    # A trailing slash redirects onto the same dependency; it is not a bypass.
    assert client.post("/api/v1/fine-tune/", json=body).status_code == 401

    bad = client.post(
        "/api/v1/fine-tune", json=body, headers={"Authorization": "Bearer not-a-token"}
    )
    assert bad.status_code == 401
    no_exp = _token({"role": "admin"}, exp_in=None)
    assert (
        client.post(
            "/api/v1/fine-tune", json=body, headers={"Authorization": f"Bearer {no_exp}"}
        ).status_code
        == 401
    )

    operator = _token({"role": "operator"})
    op_headers = {"Authorization": f"Bearer {operator}"}
    assert client.post("/api/v1/fine-tune", json=body, headers=op_headers).status_code == 403
    assert client.get("/api/v1/training/jobs", headers=op_headers).status_code == 200

    admin = _token({"role": "admin"})
    started = client.post(
        "/api/v1/fine-tune", json=body, headers={"Authorization": f"Bearer {admin}"}
    )
    assert started.status_code == 200, started.text

    # /query is intentionally unauthenticated. Turning auth on must not lock it.
    public = client.post("/api/v1/query", json={"question": "What is 2 + 2?", "domain": "math"})
    assert public.status_code == 200


def test_queries_can_require_a_token(client, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQUIRE_AUTH_FOR_QUERIES covers every route that spends provider tokens."""
    monkeypatch.setattr(settings, "REQUIRE_AUTH_FOR_QUERIES", True)
    math = {"question": "2 + 2", "domain": "math"}
    chat = {"model": "sme-math", "messages": [{"role": "user", "content": "2 + 2"}]}
    routes = {
        "/api/v1/query": math,
        "/api/v1/query/stream": math,
        "/api/v1/collaborate": {"question": "2 + 2", "domains": ["math"]},
        "/v1/chat/completions": chat,
    }
    headers = {"Authorization": f"Bearer {_token({'sub': 'caller'})}"}  # any role
    for path, body in routes.items():
        denied = client.post(path, json=body)
        assert denied.status_code == 401, path
        assert denied.headers["WWW-Authenticate"] == "Bearer"
        assert client.post(path, json=body, headers=headers).status_code == 200, path
    denied = client.post("/v1/chat/completions", json=chat).json()
    assert denied["error"]["type"] == "authentication_error"


def test_dev_bypass_allows_fine_tune_without_a_token(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "ENABLE_AUTHENTICATION", False)
    monkeypatch.setattr("app.api.endpoints.fine_tuning._run_training_job", lambda *_a, **_k: None)
    resp = client.post("/api/v1/fine-tune", json={"dataset_path": "data.jsonl"})
    assert resp.status_code == 200
