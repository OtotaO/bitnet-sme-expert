"""Expert-level streaming behaviour, including the ways a model can misbehave."""

from __future__ import annotations

import asyncio
import gc
import warnings

import dspy
import pytest

from app.experts import base_expert
from app.experts.base_expert import _FieldEmitter
from app.experts.code_expert import CodeExpert
from app.experts.general_expert import GeneralExpert


def _lm(*responses: str) -> dspy.LM:
    """An LM that returns ``responses`` in order (the last one repeats)."""

    class Scripted(dspy.LM):
        calls = 0

        def _next(self) -> str:
            i = min(type(self).calls, len(responses) - 1)
            type(self).calls += 1
            return responses[i]

        def forward(self, prompt=None, messages=None, **kwargs):
            return super().forward(prompt, messages, mock_response=self._next(), **kwargs)

        async def aforward(self, prompt=None, messages=None, **kwargs):
            return await super().aforward(prompt, messages, mock_response=self._next(), **kwargs)

    return Scripted("openai/mock-scripted", api_key="x", cache=False)


async def _collect(expert, question: str, lm: dspy.LM, monkeypatch) -> tuple[str, dict]:
    monkeypatch.setattr(base_expert, "get_lm", lambda role="general": lm)
    deltas, final = [], {}
    async for event in expert.stream(question, {}):
        if event["type"] == "delta":
            deltas.append(event["text"])
        else:
            final = event["result"]
    return "".join(deltas), final


GOOD = (
    "[[ ## reasoning ## ]]\nr\n\n[[ ## answer ## ]]\nOttawa is the capital of Canada.\n\n"
    "[[ ## confidence ## ]]\n0.9\n\n[[ ## completed ## ]]"
)
AS_JSON = '{"reasoning": "SECRET", "answer": "The capital is Ottawa.", "confidence": 0.8}'


async def test_final_event_matches_generate_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    expert = GeneralExpert({"name": "General Expert"})
    streamed, final = await _collect(expert, "Capital?", _lm(GOOD), monkeypatch)
    generated = await expert.generate("Capital?", {})
    assert streamed == final["response"] == generated["response"]
    assert set(final["metadata"]) == set(generated["metadata"])
    assert final["metadata"]["expert_id"] == expert.id


@pytest.mark.parametrize(
    "first",
    [
        # Cut off inside the answer (what a small max_tokens does).
        "[[ ## reasoning ## ]]\nr\n\n[[ ## answer ## ]]\nOttawa is the capital of Can",
        # Answer streams fine, a later field does not parse.
        GOOD.replace("0.9", "high"),
    ],
)
async def test_unparseable_completion_raises_instead_of_streaming_a_retry(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """The non-streaming JSON retry must never be streamed over the first attempt."""
    expert = GeneralExpert({"name": "General Expert"})
    lm = _lm(first, AS_JSON)
    monkeypatch.setattr(base_expert, "get_lm", lambda role="general": lm)
    seen = ""
    with pytest.raises(Exception) as excinfo:
        async for event in expert.stream("Capital?", {}):
            if event["type"] == "delta":
                seen += event["text"]
    assert not isinstance(excinfo.value, BaseExceptionGroup)
    assert "SECRET" not in seen and "{" not in seen
    assert type(lm).calls == 1  # no silent second call


async def test_out_of_order_fields_stop_live_emission(monkeypatch: pytest.MonkeyPatch) -> None:
    swapped = (
        "[[ ## reasoning ## ]]\nr\n\n[[ ## code ## ]]\nprint(1)\n\n"
        "[[ ## explanation ## ]]\nPrints one.\n\n[[ ## completed ## ]]"
    )
    expert = CodeExpert({"name": "Code Expert"})
    streamed, final = await _collect(expert, "print one in python", _lm(swapped), monkeypatch)
    assert final["response"] == "Prints one.\n\n```python\nprint(1)\n```"
    # The code block is closed and nothing is appended after it out of order.
    assert streamed == "```python\nprint(1)\n```"


async def test_closing_the_stream_early_cleans_up_quietly(monkeypatch: pytest.MonkeyPatch) -> None:
    """A client disconnect closes the generator mid-stream, possibly from GC."""
    expert = GeneralExpert({"name": "General Expert"})
    monkeypatch.setattr(base_expert, "get_lm", lambda role="general": _lm(GOOD))

    errors: list[dict] = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: errors.append(ctx))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            before = len(asyncio.all_tasks())
            stream = expert.stream("Capital?", {})
            async for event in stream:
                if event["type"] == "delta":
                    break
            await stream.aclose()

            # And the harder case: abandoned without aclose(), finalized by the GC.
            abandoned = expert.stream("Capital?", {})
            await abandoned.__anext__()
            del abandoned
            gc.collect()
            await asyncio.sleep(0.2)
            gc.collect()
            await asyncio.sleep(0.05)
    finally:
        loop.set_exception_handler(previous)

    assert not errors, errors
    assert not [w for w in caught if "never awaited" in str(w.message)]
    assert len(asyncio.all_tasks()) <= before  # the pump task is gone


@pytest.mark.parametrize(
    ("chunks", "unfence", "expected"),
    [
        (["\n  hello", " world  \n"], False, "hello world"),
        (["a  ", "\n", "b"], False, "a  \nb"),
        (["```py", "thon\n", "    x = 1\n", "y = 2\n", "```"], True, "    x = 1\ny = 2"),
        (["``", "`\n\ndef f():\n    return 1\n```\n"], True, "\ndef f():\n    return 1"),
        (["x = `a`", " + 1"], True, "x = `a` + 1"),
        (["`", "`not a fence"], True, "``not a fence"),
        (["", "  ", ""], False, ""),
    ],
)
def test_field_emitter(chunks: list[str], unfence: bool, expected: str) -> None:
    emitter = _FieldEmitter(unfence=unfence)
    assert "".join(emitter.feed(c) for c in chunks) == expected
