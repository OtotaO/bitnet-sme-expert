"""HTTP tests that the limited routes actually enforce RATE_LIMIT.

The decorators were already on the handlers. ``ENABLE_RATE_LIMITING`` was not
read, so the documented off switch did nothing and nothing asserted a 429.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.limiter import limiter

_MATH = {"question": "What is 2 + 2?", "domain": "math"}
_LIMITED: tuple[tuple[str, dict], ...] = (
    ("/api/v1/query", _MATH),
    ("/api/v1/query/stream", _MATH),
    ("/api/v1/collaborate", {"question": "What is 2 + 2?", "domains": ["math"]}),
    ("/api/v1/feedback", {"query_id": "qry_1", "rating": 5}),
    (
        "/v1/chat/completions",
        {"model": "sme-math", "messages": [{"role": "user", "content": "What is 2 + 2?"}]},
    ),
)


@pytest.fixture
def tight_limit(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(settings, "ENABLE_RATE_LIMITING", True)
    monkeypatch.setattr(settings, "RATE_LIMIT", "1/minute")
    limiter.reset()
    yield
    limiter.reset()


def test_limited_endpoints_return_429(client: TestClient, tight_limit: None) -> None:
    for path, body in _LIMITED:
        limiter.reset()
        first = client.post(path, json=body)
        assert first.status_code == 200, (path, first.status_code, first.text)
        blocked = client.post(path, json=body)
        assert blocked.status_code == 429, (path, blocked.status_code, blocked.text)
        if path.startswith("/v1/"):
            assert blocked.json()["error"]["code"] == "rate_limit_exceeded"


def test_rate_limit_flag_disables_the_limiter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "ENABLE_RATE_LIMITING", False)
    monkeypatch.setattr(settings, "RATE_LIMIT", "1/minute")
    limiter.reset()
    for _ in range(3):
        resp = client.post("/api/v1/query", json=_MATH)
        assert resp.status_code == 200, resp.text


def test_undecorated_routes_are_not_rate_limited(client: TestClient, tight_limit: None) -> None:
    """No SlowAPI middleware, so a route without @limiter.limit is unlimited."""
    for _ in range(3):
        assert client.get("/metrics").status_code == 200
        assert client.get("/api/v1/experts").status_code == 200


def test_removed_cache_routes_are_gone(client: TestClient) -> None:
    assert client.get("/cache/stats").status_code == 404
    assert client.post("/cache/clear").status_code == 404
