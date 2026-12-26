"""DSPy LM configuration with per-role LiteLLM routing and optional MLflow tracing.

Single source of truth for which model serves which task. Providers are addressed by
LiteLLM strings (``"openai/gpt-5"``, ``"anthropic/claude-4.5-sonnet"``,
``"gemini/gemini-2.5-pro"``, ``"openai/bitnet"`` against a local bitnet.cpp server).

DSPy 3.2 has been decoupled from litellm at the import level, but its ``dspy.LM``
wrapper still uses litellm internally for chat completions — so model strings here
follow the litellm format.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import dspy
import litellm

from .config import settings

logger = logging.getLogger(__name__)


# The models `dspy.LM` treats as OpenAI reasoning models (dspy/clients/lm.py). It
# refuses to build one with another temperature or a max_tokens below 16,000.
_REASONING_MODEL = re.compile(
    r"^(?:o[1345](?:-(?:mini|nano|pro))?(?:-\d{4}-\d{2}-\d{2})?|gpt-5(?!-chat)(?:-.*)?)$"
)


@lru_cache(maxsize=64)
def _is_reasoning(model: str) -> bool:
    """Whether ``model`` rejects sampling parameters, by DSPy's rule or LiteLLM's.

    DSPy's pattern misses dotted versions, and those differ from each other:
    ``gpt-5.1`` accepts a temperature and ``gpt-5.5`` does not.
    """
    model = model.strip()
    if _REASONING_MODEL.match(model.split("/")[-1].lower()):
        return True
    try:
        name, provider, _, _ = litellm.get_llm_provider(model)
        litellm.utils.get_optional_params(model=name, custom_llm_provider=provider, temperature=0.5)
    except litellm.exceptions.UnsupportedParamsError:
        return True
    except Exception:  # an unknown provider: the first call reports it properly
        logger.debug("llm.capabilities.unknown", extra={"model": model})
    return False


def sampling(model: str, *, max_tokens: int, temperature: float | None) -> dict[str, object]:
    """``dspy.LM`` sampling arguments ``model`` accepts.

    For a reasoning model the provider fixes the temperature, and ``max_tokens``
    also pays for hidden reasoning, so values meant for a chat model are dropped.
    """
    if not _is_reasoning(model):
        return {"max_tokens": max_tokens, "temperature": temperature}
    return {"max_tokens": max_tokens if max_tokens >= 16_000 else None, "temperature": None}


@dataclass(frozen=True, slots=True)
class LMSpec:
    """A single per-role LM specification.

    ``fallbacks`` is an ordered chain tried when the primary model errors
    (provider outage, rate limit, bad key), via LiteLLM's native ``fallbacks``.
    Each entry is ``"<model>"`` or ``"<model>@<api_base>"``. A fallback never
    inherits the primary's ``api_base`` or API key — it is usually a different
    provider, and sending it the primary's endpoint or credentials would be
    both wrong and a leak — so its key comes from that provider's usual
    environment variable. Sampling parameters are shared.
    """

    model: str
    api_base: str | None = None
    api_key_env: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.7
    fallbacks: tuple[str, ...] = ()

    def build(self) -> dspy.LM:
        kwargs = sampling(self.model, max_tokens=self.max_tokens, temperature=self.temperature)
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                kwargs["api_key"] = key
        if not self.fallbacks:
            return RoleLM(self.model, **kwargs)
        return FallbackLM(self.model, fallback_chain=self.fallbacks, **kwargs)


def _fallback_entry(entry: str) -> dict[str, object]:
    """LiteLLM's form of one ``model`` or ``model@api_base`` entry."""
    # Only a URL is an api_base: "@" is also part of model names, as in
    # vertex_ai/claude-sonnet-4@20250514 and cloudflare/@cf/meta/llama-3.1-8b-instruct.
    model, *base = re.split(r"@(?=https?://)", entry, maxsplit=1)
    chain_entry: dict[str, object] = {
        "model": model.strip(),
        "api_base": base[0].strip() if base else None,
        "api_key": None,
    }
    if _is_reasoning(model):  # it would reject the primary's sampling
        chain_entry |= {"temperature": None, "max_tokens": None, "top_p": None}
    return chain_entry


class RoleLM(dspy.LM):
    """``dspy.LM``, minus a crash: on a truncated answer from a reasoning model DSPy
    looks up ``max_tokens``, which it does not set for those, and raises KeyError."""

    def _check_truncation(self, results):  # type: ignore[no-untyped-def]
        if any(getattr(c, "finish_reason", None) == "length" for c in results["choices"]):
            limit = self.kwargs.get("max_tokens") or self.kwargs.get("max_completion_tokens")
            logger.warning("llm.truncated", extra={"model": self.model, "max_tokens": limit})


class FallbackLM(RoleLM):
    """A ``dspy.LM`` that attaches a fallback chain to every call.

    The chain is rebuilt per call rather than stored in ``self.kwargs``: LiteLLM
    mutates the fallback dicts it is given (it pops ``model``), so a list shared
    across calls works exactly once.
    """

    def __init__(self, model: str, *, fallback_chain: tuple[str, ...], **kwargs: object) -> None:
        super().__init__(model, **kwargs)
        self.fallback_chain = tuple(fallback_chain)

    def _with_chain(self, kwargs: dict[str, object]) -> dict[str, object]:
        kwargs.setdefault("fallbacks", [_fallback_entry(e) for e in self.fallback_chain])
        return kwargs

    def forward(self, prompt=None, messages=None, **kwargs):  # type: ignore[no-untyped-def]
        return super().forward(prompt=prompt, messages=messages, **self._with_chain(kwargs))

    async def aforward(self, prompt=None, messages=None, **kwargs):  # type: ignore[no-untyped-def]
        return await super().aforward(prompt=prompt, messages=messages, **self._with_chain(kwargs))


_DEFAULT_SPECS: dict[str, LMSpec] = {
    "router": LMSpec(model="openai/gpt-4o-mini", max_tokens=128, temperature=0.0),
    "math": LMSpec(model="openai/gpt-4o-mini", max_tokens=2048, temperature=0.1),
    "code": LMSpec(model="anthropic/claude-haiku-4-5-20251001", max_tokens=4096, temperature=0.2),
    "general": LMSpec(model="openai/gpt-4o-mini", max_tokens=2048, temperature=0.5),
    # Grader for the opt-in LLM-as-judge eval metric; not used when serving.
    "judge": LMSpec(model="openai/gpt-4o-mini", max_tokens=512, temperature=0.0),
}


def _resolve_spec(role: str) -> LMSpec:
    """Resolve an LM spec from environment overrides or defaults.

    Env overrides allow swapping a per-role model without touching code:
    ``DSPY_LM_MATH=openai/bitnet`` plus ``DSPY_LM_MATH_API_BASE=http://localhost:8080/v1``.

    The ``_TEMPERATURE`` / ``_MAX_TOKENS`` / ``_API_*`` overrides apply on their
    own too (against the default model), so e.g. eval/optimize can pin
    ``DSPY_LM_<ROLE>_TEMPERATURE=0`` for less noisy runs without restating the
    model. ``DSPY_LM_<ROLE>_FALLBACKS`` is a comma-separated chain of LiteLLM
    fallbacks (``model`` or ``model@api_base``) tried in order when the primary
    model errors.
    """
    key = role.upper()
    base = _DEFAULT_SPECS[role]
    raw_fallbacks = os.environ.get(f"DSPY_LM_{key}_FALLBACKS")
    fallbacks = (
        tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())
        if raw_fallbacks is not None
        else base.fallbacks
    )
    return LMSpec(
        model=os.environ.get(f"DSPY_LM_{key}", base.model),
        api_base=os.environ.get(f"DSPY_LM_{key}_API_BASE", base.api_base),
        api_key_env=os.environ.get(f"DSPY_LM_{key}_API_KEY_ENV", base.api_key_env),
        max_tokens=int(os.environ.get(f"DSPY_LM_{key}_MAX_TOKENS", base.max_tokens)),
        temperature=float(os.environ.get(f"DSPY_LM_{key}_TEMPERATURE", base.temperature)),
        fallbacks=fallbacks,
    )


ROLES = tuple(_DEFAULT_SPECS)


@lru_cache(maxsize=8)
def get_lm(role: str = "general") -> dspy.LM:
    """Return a cached LM for the given role.

    Roles: ``"router"``, ``"math"``, ``"code"``, ``"general"``, ``"judge"``.
    """
    if role not in _DEFAULT_SPECS:
        raise ValueError(f"Unknown LM role: {role!r}. Valid roles: {sorted(_DEFAULT_SPECS)}")
    spec = _resolve_spec(role)
    logger.info(
        "llm.build",
        extra={"role": role, "model": spec.model, "api_base": spec.api_base},
    )
    return spec.build()


def with_overrides(
    lm: dspy.LM,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
) -> dspy.LM:
    """Return ``lm`` with per-request sampling overrides applied.

    ``None`` means "keep the role default". With no overrides the cached LM is
    returned as-is, so the common path allocates nothing.

    Reasoning models are returned unchanged: they reject sampling parameters, and
    a cap meant for the answer would be spent on hidden reasoning.
    """
    if _is_reasoning(lm.model):
        return lm
    overrides = {
        k: v
        for k, v in (("max_tokens", max_tokens), ("temperature", temperature), ("top_p", top_p))
        if v is not None
    }
    return lm.copy(**overrides) if overrides else lm


def configure_dspy(enable_mlflow: bool | None = None) -> None:
    """Configure global DSPy defaults and optional MLflow autolog.

    Called once at app startup. MLflow autolog gives free OpenTelemetry-based
    tracing of every module call. Toggled by ``MLFLOW_TRACKING_URI`` being set,
    or the explicit arg. (``scripts/optimize.py`` configures its own MLflow run
    to log baseline/optimized/delta metrics + the receipt when
    ``MLFLOW_TRACKING_URI`` is set; the committed receipts under ``eval/receipts/``
    are the source of truth either way.)
    """
    dspy.configure(
        lm=get_lm("general"),
        async_max_workers=settings.MAX_CONCURRENT_REQUESTS,
        track_usage=True,  # so responses report real token counts
    )

    enable = (
        enable_mlflow if enable_mlflow is not None else bool(os.environ.get("MLFLOW_TRACKING_URI"))
    )
    if not enable:
        logger.info("llm.mlflow_disabled")
        return

    try:
        import mlflow

        mlflow.dspy.autolog()
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
        experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME", "dspy-sme-expert")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        logger.info(
            "llm.mlflow_enabled", extra={"tracking_uri": tracking_uri, "experiment": experiment}
        )
    except Exception:
        logger.exception("llm.mlflow_setup_failed")


def reset_caches() -> None:
    """Drop cached LMs. Useful for tests."""
    get_lm.cache_clear()
