"""Pytest fixtures for dspy-sme-expert.

The key fixture is ``stub_lm`` — a ``dspy.utils.DummyLM`` configured with the
canned outputs each test needs. This lets us exercise the full DSPy pipeline
without hitting real provider APIs.
"""

from __future__ import annotations

import os
from collections.abc import Generator, Iterable

import dspy
import pytest

# Make sure config is loaded against a known-safe env before app modules import.
os.environ.setdefault("ENVIRONMENT", "testing")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
# Tests switch authentication on; enforcing it requires a real-looking secret.
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-signing-key-0123456789abcdef")
# The limiter reads this flag on each request. Tests opt out so a tight
# RATE_LIMIT in the environment cannot flake the suite.
os.environ.setdefault("ENABLE_RATE_LIMITING", "false")


@pytest.fixture
def stub_responses() -> dict[str, object]:
    """Canned predictions keyed by signature/module class name."""
    return {}


@pytest.fixture
def stub_lm(stub_responses: dict[str, object]) -> Generator[dspy.LM, None, None]:
    """Install a DummyLM as the global DSPy LM for the duration of the test."""
    answers: Iterable = stub_responses.get("answers") or [
        {
            "reasoning": "stub",
            "answer": "stub-answer",
            "explanation": "stub",
            "code": "pass",
            "domain": "general",
            "confidence": 0.9,
        }
    ]
    lm = dspy.utils.DummyLM(answers)
    with dspy.context(lm=lm, async_max_workers=1):
        yield lm


@pytest.fixture
def sample_math_query() -> dict[str, object]:
    return {"question": "What is the derivative of x^2 + 3x + 2?", "domain": "math"}


@pytest.fixture
def sample_code_query() -> dict[str, object]:
    return {
        "question": "Write a Python function to calculate fibonacci numbers",
        "domain": "code",
        "context": {"language": "python"},
    }


@pytest.fixture
def sample_general_query() -> dict[str, object]:
    return {"question": "What is the capital of France?", "domain": "general"}


# ---------------------------------------------------------------------------
# Offline end-to-end LMs
#
# ``mock_response`` is LiteLLM's built-in test hook: the real ``dspy.LM`` →
# LiteLLM → adapter → parser path runs (including true chunked streaming), only
# the network call is replaced. Unlike ``DummyLM`` this exercises streaming and
# usage accounting, so API-level tests can cover them without a provider key.
# ---------------------------------------------------------------------------

MOCK_COMPLETIONS: dict[str, str] = {
    "router": (
        "[[ ## reasoning ## ]]\nIt asks about a place.\n\n"
        "[[ ## domain ## ]]\ngeneral\n\n[[ ## confidence ## ]]\n0.87\n\n[[ ## completed ## ]]"
    ),
    "general": (
        "[[ ## reasoning ## ]]\nRecall the capital.\n\n"
        "[[ ## answer ## ]]\nOttawa is the capital of Canada.\n\n"
        "[[ ## confidence ## ]]\n0.9\n\n[[ ## completed ## ]]"
    ),
    "code": (
        "[[ ## reasoning ## ]]\nUse a loop.\n\n"
        "[[ ## explanation ## ]]\nMultiply up to n.\n\n"
        "[[ ## code ## ]]\n```python\ndef factorial(n):\n    r = 1\n"
        "    for i in range(2, n + 1):\n        r *= i\n    return r\n```\n\n[[ ## completed ## ]]"
    ),
    "math": (
        "[[ ## next_thought ## ]]\nDone.\n\n[[ ## next_tool_name ## ]]\nfinish\n\n"
        "[[ ## next_tool_args ## ]]\n{}\n\n[[ ## reasoning ## ]]\nPower rule.\n\n"
        "[[ ## answer ## ]]\n2*x\n\n[[ ## completed ## ]]"
    ),
}


def make_mock_lm(role: str, **kwargs: object) -> dspy.LM:
    return dspy.LM(
        f"openai/mock-{role}",
        api_key="test",
        mock_response=MOCK_COMPLETIONS[role],
        cache=False,
        **kwargs,
    )


@pytest.fixture
def mock_lms(monkeypatch: pytest.MonkeyPatch) -> dict[str, dspy.LM]:
    """Route every LM role to an offline mock. Returns the LMs for inspection."""
    from app.experts import base_expert
    from app.services import expert_service

    lms = {role: make_mock_lm(role) for role in MOCK_COMPLETIONS}
    monkeypatch.setattr(base_expert, "get_lm", lambda role="general": lms[role])
    monkeypatch.setattr(expert_service, "get_lm", lambda role="general": lms[role])
    return lms


@pytest.fixture
def client(mock_lms: dict[str, dspy.LM], monkeypatch: pytest.MonkeyPatch) -> Generator:
    """A TestClient over the real app (lifespan included) with offline LMs."""
    from fastapi.testclient import TestClient

    from app import main
    from app.main import app

    # dspy.configure() is once-per-process-task; each TestClient runs its
    # lifespan in a fresh task. Every LM call in the app sets its own
    # dspy.context(lm=...), so the global configure is not needed here.
    monkeypatch.setattr(main, "configure_dspy", lambda *a, **k: None)

    with TestClient(app) as test_client:
        yield test_client
