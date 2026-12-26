"""Base expert — thin wrapper around a DSPy module.

The expert holds a ``dspy.Module``, configures it with a domain-specific LM via
``dspy.context(...)`` on every call, optionally loads a compiled / optimized
version from disk, and converts the resulting ``dspy.Prediction`` into the dict
shape the API contract still uses.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dspy
from dspy.streaming import StreamListener, StreamResponse

from ..llm import get_lm, with_overrides
from ..models.expert import BaseExpert as AbstractExpert
from ..schemas.base import ExpertDomain, unit_interval
from ..schemas.response import ExpertOutput

logger = logging.getLogger(__name__)

# Tokens added to a caller's ``max_tokens`` for the non-answer parts of a
# structured completion (see ``DSPyExpert._request_lm``), and the overall ceiling.
STRUCTURE_TOKEN_RESERVE = 512
MAX_COMPLETION_TOKENS = 8192

COMPILED_DIR = Path(__file__).resolve().parent.parent.parent / "compiled"


class DSPyExpert(AbstractExpert):
    """Base for experts that delegate to a ``dspy.Module``."""

    DOMAIN: ExpertDomain
    LM_ROLE: str = "general"
    # Output fields streamed token-by-token by :meth:`stream`, in signature order.
    STREAM_FIELDS: tuple[str, ...] = ("answer",)
    # Streamed fields whose value is code: a Markdown fence the model wraps
    # around them is dropped, since ``_stream_wrap`` supplies the fence.
    UNFENCE_FIELDS: tuple[str, ...] = ()

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        config = dict(config or {})
        config.setdefault("name", self.__class__.__name__)
        config.setdefault("description", f"{self.__class__.__name__} expert")
        config.setdefault("domain", self.DOMAIN.value)
        super().__init__(config)
        self.id: str = str(uuid.uuid4())
        self.program: dspy.Module | None = None
        self._raw_program: dspy.Module | None = None  # un-asyncified, for streamify

    # -- subclass contract ---------------------------------------------------

    def _program_inputs(self, input_text: str, context: dict[str, Any]) -> dict[str, Any]:
        """Keyword arguments for the program call. Override for other signatures."""
        return {"question": input_text}

    def _stream_wrap(self, field: str, inputs: dict[str, Any]) -> tuple[str, str]:
        """``(prefix, suffix)`` emitted around a streamed field. Default: none."""
        return ("", "")

    def _build_program(self) -> dspy.Module:  # pragma: no cover - abstract
        raise NotImplementedError

    def _format_prediction(self, prediction: dspy.Prediction) -> dict[str, Any]:
        """Convert a Prediction to ``{response, metadata}``. Override for richer shapes."""
        return {
            "response": str(prediction.toDict() if hasattr(prediction, "toDict") else prediction)
        }

    # -- lifecycle -----------------------------------------------------------

    async def _initialize(self) -> None:
        program = self._build_program()
        compiled = COMPILED_DIR / f"{self.DOMAIN.value}.json"
        if compiled.exists():
            try:
                program.load(str(compiled))
                logger.info("expert.compiled.loaded", extra={"path": str(compiled)})
            except Exception:
                logger.exception("expert.compiled.load_failed", extra={"path": str(compiled)})
                # The load may have replaced some predictors before it failed.
                program = self._build_program()
        self._raw_program = program
        self.program = dspy.asyncify(program)

    def _request_lm(self, kwargs: dict[str, Any]) -> dspy.LM:
        """The role LM with this request's sampling overrides (``None`` = default).

        ``max_tokens`` is the caller's budget for the *answer*, but the provider
        cap covers the whole structured completion — reasoning, field markers
        and trailing fields too. Passing it through verbatim truncates the
        completion before the answer is reached, so a fixed reserve is added.
        The cap a caller sees is therefore approximate, not exact.
        """
        max_tokens = kwargs.get("max_tokens")
        if max_tokens is not None:
            max_tokens = min(MAX_COMPLETION_TOKENS, int(max_tokens) + STRUCTURE_TOKEN_RESERVE)
        return with_overrides(
            get_lm(self.LM_ROLE),
            max_tokens=max_tokens,
            temperature=kwargs.get("temperature"),
            top_p=kwargs.get("top_p"),
        )

    def _finalize(self, prediction: dspy.Prediction, lm: dspy.LM, elapsed: float) -> dict[str, Any]:
        raw = self._format_prediction(prediction)
        raw.setdefault("sources", [])
        usage = _usage_totals(prediction)
        raw.setdefault("tokens_used", usage["total_tokens"])
        meta = raw.setdefault("metadata", {})
        if "confidence" in meta:
            meta["confidence"] = unit_interval(meta["confidence"])
            raw.setdefault("confidence", meta["confidence"])
        meta.update(
            {
                "expert": self.config.name,
                "expert_id": self.id,
                "expert_name": self.config.name,
                "expert_domain": self.DOMAIN.value,
                "domain": self.DOMAIN.value,
                "model": getattr(lm, "model", "unknown"),
                "processing_time": elapsed,
                "timestamp": datetime.now(UTC).isoformat(),
                "tokens_used": raw["tokens_used"],
                "usage": usage,
            }
        )
        # Validate against the canonical envelope so contract violations from a
        # subclass's _format_prediction surface here, not at the API boundary.
        return ExpertOutput.model_validate(raw).model_dump()

    async def _generate_impl(
        self, input_text: str, context: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        if self.program is None:
            await self.initialize()
        assert self.program is not None

        start = time.perf_counter()
        lm = self._request_lm(kwargs)
        with dspy.context(lm=lm, track_usage=True):
            prediction = await self._invoke(input_text, context, **kwargs)
        return self._finalize(prediction, lm, time.perf_counter() - start)

    async def _invoke(self, input_text: str, context: dict[str, Any], **_: Any) -> dspy.Prediction:
        assert self.program is not None
        return await self.program(**self._program_inputs(input_text, context))

    async def stream(  # noqa: PLR0915 - one delta state machine, kept in one place
        self, input_text: str, context: dict[str, Any] | None = None, **kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream the answer as it is generated.

        Yields ``{"type": "delta", "text": ...}`` events as the model produces
        the fields in :attr:`STREAM_FIELDS`, then exactly one
        ``{"type": "final", "result": ...}`` carrying the same envelope
        :meth:`generate` returns.

        What a consumer may rely on:

        * ``final`` is authoritative. In the normal case the concatenated deltas
          equal ``result["response"]``; when nothing was streamed (the math
          fast-path, a cache hit) the whole response arrives as one delta.
        * The deltas are best-effort when the model misbehaves — fields emitted
          out of order, prose around a code fence. Live emission then stops
          early and the deltas can be a prefix of, or differ from, the final
          response.
        * A response that cannot be parsed (including one truncated by a small
          ``max_tokens``) raises instead of being silently retried: the
          non-streaming path's JSON-adapter retry would otherwise be streamed
          on top of the first attempt.
        """
        if not self.initialized:
            await self.initialize()
        assert self._raw_program is not None

        context = context or {}
        inputs = self._program_inputs(input_text, context)
        listeners = [
            StreamListener(
                signature_field_name=field, predict=predictor, predict_name=name, allow_reuse=True
            )
            for name, predictor in self._raw_program.named_predictors()
            for field in self.STREAM_FIELDS
            if field in predictor.signature.output_fields
        ]
        # Listeners carry per-call state, so the streamified program is built per
        # request rather than shared.
        streamed = dspy.streamify(
            self._raw_program, stream_listeners=listeners, async_streaming=True
        )

        start = time.perf_counter()
        lm = self._request_lm(kwargs)

        # The program runs in its own task and hands chunks over a queue. Both
        # ``dspy.context`` (a ContextVar token) and dspy's internal task group
        # must be exited by the task that entered them; this generator, though,
        # can be closed from anywhere — on a client disconnect it is finalized
        # by the garbage collector in a different task. Keeping them inside the
        # pump means closing the generator only ever has to cancel one task,
        # which also stops the upstream LM call.
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def pump() -> None:
            try:
                with dspy.context(
                    lm=lm,
                    track_usage=True,
                    adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),
                ):
                    async with contextlib.aclosing(streamed(**inputs)) as chunks:
                        async for chunk in chunks:
                            queue.put_nowait(("chunk", chunk))
                queue.put_nowait(("end", None))
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                queue.put_nowait(("error", _unwrap_exception_group(exc)))

        task = asyncio.create_task(pump())
        order = {name: i for i, name in enumerate(self.STREAM_FIELDS)}
        emitted = ""
        field: str | None = None
        emitter: _FieldEmitter | None = None
        prefix = suffix = ""
        live = True  # False once a field arrives out of order; see docstring
        prediction: dspy.Prediction | None = None

        try:
            while True:
                kind, chunk = await queue.get()
                if kind == "end":
                    break
                if kind == "error":
                    raise chunk
                if isinstance(chunk, dspy.Prediction):
                    prediction = chunk
                    continue
                if not live or not isinstance(chunk, StreamResponse):
                    continue
                out = ""
                if emitter is None or chunk.signature_field_name != field:
                    if emitter is not None and emitter.started:
                        out += suffix  # close the previous field
                    if field is not None and order[chunk.signature_field_name] < order[field]:
                        live = False
                        if out:
                            emitted += out
                            yield {"type": "delta", "text": out}
                        continue
                    field = chunk.signature_field_name
                    prefix, suffix = self._stream_wrap(field, inputs)
                    emitter = _FieldEmitter(unfence=field in self.UNFENCE_FIELDS)
                was_started = emitter.started
                visible = emitter.feed(chunk.chunk or "")
                if emitter.started and not was_started:
                    out += prefix if (emitted or out) else prefix.lstrip()
                out += visible
                if out:
                    emitted += out
                    yield {"type": "delta", "text": out}
        finally:
            if not task.done():
                task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

        if prediction is None:
            raise RuntimeError("program finished without a prediction")
        result = self._finalize(prediction, lm, time.perf_counter() - start)

        # Close the last field and reconcile with the canonical response, so the
        # deltas add up to ``result["response"]`` whenever the two agree.
        full = result["response"]
        if full.startswith(emitted):
            rest = full[len(emitted) :]
        else:
            rest = suffix if (live and emitter is not None and emitter.started) else ""
        if rest:
            yield {"type": "delta", "text": rest}
        yield {"type": "final", "result": result}

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "model": getattr(get_lm(self.LM_ROLE), "model", "unknown")}

    async def _cleanup(self) -> None:
        self.program = None
        self._raw_program = None


class _FieldEmitter:
    """Turns one field's raw stream chunks into clean visible text.

    Drops leading whitespace, holds trailing whitespace back until more text
    proves it is interior, and (``unfence``) removes a Markdown fence the model
    wrapped around the value. Whatever is still held when the field ends is
    discarded — that is exactly the trailing whitespace / closing fence.
    """

    def __init__(self, *, unfence: bool = False) -> None:
        self.started = False
        self._check_fence = unfence
        self._tail = " \t\r\n`" if unfence else " \t\r\n"
        self._head = ""
        self._held = ""

    def feed(self, text: str) -> str:
        if not self.started:
            self._head = (self._head + text).lstrip()
            head = self._head
            if not head:
                return ""
            if self._check_fence:
                if len(head) < 3 and "```".startswith(head):
                    return ""  # might still turn out to be an opening fence
                if head.startswith("```"):
                    if "\n" not in head:
                        return ""  # still inside the fence's info string
                    # Past the fence line the body is code: keep its indentation.
                    head = head.split("\n", 1)[1]
            self.started = True
            text, self._head = head, ""
        text = self._held + text
        visible = text.rstrip(self._tail)
        self._held = text[len(visible) :]
        return visible


def _unwrap_exception_group(exc: BaseException) -> BaseException:
    """Peel single-child exception groups (anyio task groups) to the real error."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


def _usage_totals(prediction: dspy.Prediction) -> dict[str, int]:
    """Sum token usage across every LM call behind ``prediction``."""
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    try:
        usage = prediction.get_lm_usage() or {}
    except Exception:
        return totals
    for per_model in usage.values():
        for key in totals:
            totals[key] += int(per_model.get(key) or 0)
    return totals
