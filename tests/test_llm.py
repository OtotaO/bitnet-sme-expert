"""LM-spec resolution, per-request overrides, and the fallback chain."""

from __future__ import annotations

import dspy
import pytest

from app import llm


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    llm.reset_caches()


def test_fallbacks_default_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DSPY_LM_MATH_FALLBACKS", raising=False)
    assert llm._resolve_spec("math").fallbacks == ()
    assert "fallbacks" not in llm._resolve_spec("math").build().kwargs


def test_fallbacks_env_is_parsed_and_passed_to_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DSPY_LM_MATH_FALLBACKS", " openai/gpt-4o , anthropic/claude-x ,")
    spec = llm._resolve_spec("math")
    assert spec.fallbacks == ("openai/gpt-4o", "anthropic/claude-x")
    assert spec.build().kwargs["fallbacks"] == ["openai/gpt-4o", "anthropic/claude-x"]


def test_fallback_chain_serves_when_the_primary_fails() -> None:
    """Real LiteLLM fallback path: the primary errors, the fallback answers."""
    lm = dspy.LM(
        "openai/primary-down",
        api_key="x",
        api_base="http://127.0.0.1:9",  # nothing listens here
        cache=False,
        num_retries=0,
        fallbacks=[{"model": "openai/backup", "api_key": "x", "mock_response": "from the backup"}],
    )
    assert lm("ping") == ["from the backup"]


def test_with_overrides_returns_same_lm_when_nothing_is_set() -> None:
    lm = dspy.LM("openai/x", api_key="x", max_tokens=100, temperature=0.5)
    assert llm.with_overrides(lm) is lm
    assert llm.with_overrides(lm, max_tokens=None, temperature=None, top_p=None) is lm


def test_with_overrides_copies_and_leaves_the_cached_lm_alone() -> None:
    lm = dspy.LM("openai/x", api_key="x", max_tokens=100, temperature=0.5)
    derived = llm.with_overrides(lm, max_tokens=32, temperature=0.0, top_p=0.9)
    assert derived is not lm
    assert (derived.kwargs["max_tokens"], derived.kwargs["temperature"]) == (32, 0.0)
    assert derived.kwargs["top_p"] == 0.9
    assert (lm.kwargs["max_tokens"], lm.kwargs["temperature"]) == (100, 0.5)
    assert "top_p" not in lm.kwargs


def test_judge_role_is_deterministic_by_default() -> None:
    assert llm._resolve_spec("judge").temperature == 0.0
