"""LM-spec resolution, per-request overrides, and the fallback chain."""

from __future__ import annotations

import asyncio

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


def test_fallbacks_env_is_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DSPY_LM_MATH_FALLBACKS", " openai/gpt-4o , local/m@http://h:1/v1 ,")
    spec = llm._resolve_spec("math")
    assert spec.fallbacks == ("openai/gpt-4o", "local/m@http://h:1/v1")
    lm = spec.build()
    assert isinstance(lm, llm.FallbackLM)
    # Never stored in kwargs: LiteLLM mutates the dicts, so they are rebuilt per call.
    assert "fallbacks" not in lm.kwargs
    assert lm._with_chain({})["fallbacks"] == [
        {"model": "openai/gpt-4o", "api_base": None, "api_key": None},
        {"model": "local/m", "api_base": "http://h:1/v1", "api_key": None},
    ]
    # Per-request copies keep the chain.
    assert llm.with_overrides(lm, temperature=0.0).fallback_chain == spec.fallbacks


@pytest.mark.parametrize("use_async", [False, True])
def test_fallback_does_not_inherit_the_primary_endpoint_or_key(
    monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    """A fallback must not get the primary's base/key.

    LiteLLM passes both on when the two models share a provider prefix, as
    ``openai/<local model>`` and ``openai/gpt-4o-mini`` do.
    """
    import litellm

    seen: list[dict] = []
    real_sync, real_async = litellm.completion, litellm.acompletion

    def record(kwargs: dict) -> dict:
        seen.append({k: kwargs.get(k) for k in ("model", "api_base", "api_key")})
        if kwargs["model"] == "openai/backup":
            return {**kwargs, "mock_response": "from the backup"}
        return kwargs

    async def spy_async(**kwargs):
        return await real_async(**record(kwargs))

    # Which of the two LiteLLM retries through depends on its version.
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: real_sync(**record(kwargs)))
    monkeypatch.setattr(litellm, "acompletion", spy_async)
    monkeypatch.setenv("PRIMARY_KEY", "primary-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "provider-env-key")
    lm = llm.LMSpec(
        model="openai/primary-down",
        api_base="http://127.0.0.1:9",  # nothing listens here
        api_key_env="PRIMARY_KEY",
        fallbacks=("openai/backup",),
    ).build()
    lm.cache = False
    lm.num_retries = 0

    # Twice: LiteLLM consumes the fallback dicts it is handed, so a chain that
    # is not rebuilt per call works exactly once.
    def ask(prompt: str) -> list[str]:
        return asyncio.run(lm.acall(prompt)) if use_async else lm(prompt)

    assert ask("ping") == ["from the backup"]
    assert ask("ping again") == ["from the backup"]
    backups = [s for s in seen if s["model"] == "openai/backup"]
    assert len(backups) >= 2, seen
    assert all(b["api_base"] is None and b["api_key"] != "primary-secret" for b in backups)


def test_reasoning_models_are_not_given_conflicting_overrides() -> None:
    lm = dspy.LM("openai/o3-mini", api_key="x", temperature=1.0, max_tokens=16000)
    assert "max_completion_tokens" in lm.kwargs  # how dspy marks a reasoning model
    assert llm.with_overrides(lm, max_tokens=64, temperature=0.2, top_p=0.5) is lm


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


@pytest.mark.parametrize("model", ["openai/gpt-5", "openai/gpt-5.5", "openai/o3"])
def test_reasoning_models_can_serve_a_role(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """DSPy refuses to build one with a chat model's sampling, which stopped startup."""
    monkeypatch.setenv("DSPY_LM_GENERAL", model)
    monkeypatch.setenv("DSPY_LM_GENERAL_TEMPERATURE", "0.0")
    lm = llm.get_lm("general")
    assert lm.kwargs["temperature"] is None
    assert lm.kwargs.get("max_completion_tokens") is None
    assert lm.kwargs.get("max_tokens") is None
    assert llm.with_overrides(lm, max_tokens=64, temperature=0.2, top_p=0.5) is lm
    entry = llm._fallback_entry(model)
    assert (entry["temperature"], entry["max_tokens"], entry["top_p"]) == (None, None, None)


def test_truncated_reasoning_answer_is_not_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setenv("DSPY_LM_GENERAL", "openai/gpt-5")
    lm = llm.get_lm("general")
    lm._check_truncation({"choices": [SimpleNamespace(finish_reason="length")]})


def test_chat_models_keep_their_sampling() -> None:
    assert llm.sampling("openai/gpt-5-chat", max_tokens=64, temperature=0.0) == {
        "max_tokens": 64,
        "temperature": 0.0,
    }


@pytest.mark.parametrize(
    "model",
    ["vertex_ai/claude-sonnet-4@20250514", "cloudflare/@cf/meta/llama-3.1-8b-instruct"],
)
def test_an_at_sign_in_a_model_name_is_not_an_endpoint(model: str) -> None:
    assert llm._fallback_entry(model)["model"] == model
    assert llm._fallback_entry(model)["api_base"] is None
    with_base = llm._fallback_entry(f"{model}@https://h/v1")
    assert (with_base["model"], with_base["api_base"]) == (model, "https://h/v1")


def test_documented_huggingface_model_strings_reach_the_router() -> None:
    from litellm.llms.huggingface.chat.transformation import HuggingFaceChatConfig

    url = HuggingFaceChatConfig().get_complete_url(None, "k", "Qwen/Qwen2.5-7B:cheapest", {}, {})
    assert url == "https://router.huggingface.co/v1/chat/completions"
