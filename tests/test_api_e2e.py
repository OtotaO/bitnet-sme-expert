"""End-to-end API tests over the real app with offline (mocked-transport) LMs.

Everything between the HTTP request and the provider call is real: routing,
the DSPy programs and adapters, streaming, usage accounting, the response
envelope. See the ``mock_lms`` / ``client`` fixtures in ``conftest.py``.
"""

from __future__ import annotations

import json

import dspy
import pytest
from fastapi.testclient import TestClient


def _sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for frame in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_query_routes_and_reports_real_usage(client: TestClient) -> None:
    resp = client.post("/api/v1/query", json={"question": "What is the capital of Canada?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    data = body["data"]
    assert body["query_id"].startswith("qry_")
    assert data["domain"] == "general"
    assert data["response"] == "Ottawa is the capital of Canada."
    assert data["confidence"] == pytest.approx(0.9)
    assert data["metadata"]["routing_confidence"] == pytest.approx(0.87)
    assert data["tokens_used"] > 0  # previously always 0
    assert data["metadata"]["usage"]["total_tokens"] == data["tokens_used"]


def test_query_math_fast_path_needs_no_lm(client: TestClient) -> None:
    resp = client.post("/api/v1/query", json={"question": "What is 1/2 + 1/3?", "domain": "math"})
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["response"].startswith("5/6")
    assert data["tokens_used"] == 0


def test_query_code_unwraps_model_fences(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/query", json={"question": "Write factorial in Python", "domain": "code"}
    )
    data = resp.json()["data"]
    assert data["metadata"]["code"].startswith("def factorial(n):")
    assert data["response"].count("```") == 2  # one fence, not a fence inside a fence
    assert data["metadata"]["language"] == "python"


def test_request_sampling_params_reach_the_lm(
    client: TestClient, mock_lms: dict[str, dspy.LM], monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.experts import base_expert

    seen: list[dict] = []
    original = base_expert.with_overrides

    def spy(lm: dspy.LM, **overrides: object) -> dspy.LM:
        derived = original(lm, **overrides)
        seen.append(dict(derived.kwargs))
        return derived

    monkeypatch.setattr(base_expert, "with_overrides", spy)
    body = {"question": "Capital?", "domain": "general", "max_tokens": 64, "temperature": 0.25}
    assert client.post("/api/v1/query", json=body).status_code == 200
    # The caller's cap is an answer budget; a fixed reserve covers the rest of
    # the structured completion (reasoning, field markers).
    assert seen[-1]["max_tokens"] == 64 + base_expert.STRUCTURE_TOKEN_RESERVE
    assert seen[-1]["temperature"] == 0.25

    # Omitted params keep the role default rather than a silent request default.
    assert client.post(
        "/api/v1/query", json={"question": "Capital?", "domain": "general"}
    ).is_success
    assert seen[-1].get("max_tokens") == mock_lms["general"].kwargs.get("max_tokens")
    assert "top_p" not in seen[-1]


def test_query_rejects_blank_and_oversized_questions(client: TestClient) -> None:
    assert client.post("/api/v1/query", json={"question": "   "}).status_code == 422
    assert client.post("/api/v1/query", json={"question": "x" * 4001}).status_code == 422
    assert client.post("/api/v1/query/stream", json={"question": " "}).status_code == 422


def test_query_stream_emits_meta_deltas_done(client: TestClient) -> None:
    resp = client.post("/api/v1/query/stream", json={"question": "Capital of Canada?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _sse(resp.text)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done"
    assert events[0][1]["domain"] == "general"

    deltas = [data["text"] for kind, data in events if kind == "delta"]
    assert len(deltas) > 1, "expected incremental chunks, not one buffered answer"
    done = events[-1][1]["data"]
    assert "".join(deltas) == done["response"] == "Ottawa is the capital of Canada."
    assert done["tokens_used"] > 0


def test_query_stream_code_is_one_clean_fenced_block(client: TestClient) -> None:
    resp = client.post(
        "/api/v1/query/stream", json={"question": "Write factorial in Python", "domain": "code"}
    )
    events = _sse(resp.text)
    streamed = "".join(data["text"] for kind, data in events if kind == "delta")
    done = events[-1][1]["data"]
    assert streamed == done["response"]
    assert streamed.startswith("Multiply up to n.\n\n```python\ndef factorial(n):")
    assert streamed.endswith("return r\n```")


def test_query_stream_fast_path_still_delivers_the_answer(client: TestClient) -> None:
    resp = client.post("/api/v1/query/stream", json={"question": "2 + 2", "domain": "math"})
    events = _sse(resp.text)
    deltas = [data["text"] for kind, data in events if kind == "delta"]
    assert "".join(deltas) == events[-1][1]["data"]["response"]
    assert deltas[0].startswith("4")


def test_query_stream_reports_failure_in_band(
    client: TestClient, mock_lms: dict[str, dspy.LM]
) -> None:
    mock_lms["general"] = dspy.LM(
        "openai/mock-broken", api_key="x", api_base="http://127.0.0.1:9", cache=False, num_retries=0
    )
    resp = client.post("/api/v1/query/stream", json={"question": "Capital?", "domain": "general"})
    assert resp.status_code == 200  # headers were already sent
    events = _sse(resp.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["query_id"].startswith("qry_")
    # The real error type, not the task-group wrapper it travelled in.
    assert "ExceptionGroup" not in events[-1][1]["error"]


def test_collaborate_returns_every_expert(client: TestClient) -> None:
    resp = client.post("/api/v1/collaborate", json={"question": "What is 6 * 7?"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert {v["domain"] for v in body["data"].values()} == {"math", "code", "general"}
    assert body["summary"].startswith("3/3")


# ---------------------------------------------------------------------------
# OpenAI-compatible surface
# ---------------------------------------------------------------------------


def test_openai_models_lists_the_experts(client: TestClient) -> None:
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["sme-auto", "sme-math", "sme-code", "sme-general"]


def test_openai_chat_completion(client: TestClient) -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "sme-auto",
            "messages": [{"role": "user", "content": "What is the capital of Canada?"}],
            "temperature": 0,
            "frequency_penalty": 0.1,  # unknown-to-us OpenAI params must not 422
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == "sme-auto"
    choice = body["choices"][0]
    assert choice["message"] == {
        "role": "assistant",
        "content": "Ottawa is the capital of Canada.",
    }
    assert choice["finish_reason"] == "stop"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] > 0


def test_openai_chat_completion_stream(client: TestClient) -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "sme-general",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Capital?"}]}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert resp.status_code == 200
    frames = [f.removeprefix("data: ") for f in resp.text.strip().split("\n\n")]
    assert frames[-1] == "[DONE]"
    chunks = [json.loads(f) for f in frames[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert content == "Ottawa is the capital of Canada."
    finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    assert finishes[-1] == "stop" and set(finishes[:-1]) == {None}
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] > 0


def test_openai_errors_use_the_openai_shape(client: TestClient) -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"

    resp = client.post(
        "/v1/chat/completions",
        json={"model": "sme-auto", "messages": [{"role": "system", "content": "be brief"}]},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "invalid_request_error"


def test_openai_upstream_failure_is_a_502(client: TestClient, mock_lms: dict[str, dspy.LM]) -> None:
    mock_lms["general"] = dspy.LM(
        "openai/mock-broken", api_key="x", api_base="http://127.0.0.1:9", cache=False, num_retries=0
    )
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "sme-general", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "upstream_error"


def test_build_question_folds_history_and_drops_oldest_first() -> None:
    from app.api.endpoints.openai_compat import ChatMessage, build_question
    from app.schemas.request import MAX_QUESTION_LEN

    def msg(role: str, content: str) -> ChatMessage:
        return ChatMessage(role=role, content=content)  # type: ignore[arg-type]

    assert build_question([msg("user", "2 + 2")]) == "2 + 2"  # untouched: keeps the fast-path
    assert build_question([msg("assistant", "hello")]) is None

    folded = build_question(
        [
            msg("system", "Answer tersely."),
            msg("user", "Capital of France?"),
            msg("assistant", "Paris."),
            msg("user", "And of Canada?"),
        ]
    )
    assert folded is not None
    assert folded.index("Answer tersely.") < folded.index("user: Capital of France?")
    assert folded.index("assistant: Paris.") < folded.index("Question:\nAnd of Canada?")

    long = build_question(
        [msg("user", "OLDEST " + "a" * 3000), msg("assistant", "b" * 3000), msg("user", "final?")]
    )
    assert long is not None and len(long) <= MAX_QUESTION_LEN
    assert "OLDEST" not in long and long.endswith("final?")


def test_openai_accepts_any_positive_token_cap(client: TestClient) -> None:
    # Clients probe with max_tokens=1 and ask for far more than we serve; both
    # must be accepted (and clamped), not rejected.
    for cap in (1, 5, 1_000_000):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "sme-general",
                "messages": [{"role": "user", "content": "Capital?"}],
                "max_tokens": cap,
            },
        )
        assert resp.status_code == 200, (cap, resp.text)


def test_openai_validation_errors_use_the_openai_shape(client: TestClient) -> None:
    for body in (
        {"model": "sme-auto", "messages": []},
        {"model": "sme-auto"},
        {"model": "sme-auto", "messages": [{"role": "user", "content": "x"}], "temperature": 9},
        {"model": "sme-auto", "messages": [{"role": "user", "content": "x"}] * 300},
    ):
        resp = client.post("/v1/chat/completions", json=body)
        assert resp.status_code == 400, resp.text
        error = resp.json()["error"]
        assert error["type"] == "invalid_request_error" and error["message"]
    # The native API keeps its own validation shape and status.
    assert client.post("/api/v1/query", json={}).status_code == 422


def test_openai_router_failure_is_a_502_not_a_500(
    client: TestClient, mock_lms: dict[str, dspy.LM]
) -> None:
    mock_lms["router"] = dspy.LM(
        "openai/mock-broken", api_key="x", api_base="http://127.0.0.1:9", cache=False, num_retries=0
    )
    for stream in (False, True):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "sme-auto",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream,
            },
        )
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "upstream_error"


def test_openai_rate_limit_uses_the_openai_shape(client: TestClient) -> None:
    from limits import parse
    from slowapi.errors import RateLimitExceeded
    from slowapi.wrappers import Limit

    from app import main

    limit = Limit(parse("2/minute"), lambda: "k", None, False, None, None, None, 1, False)
    exc = RateLimitExceeded(limit)

    class Req:
        class url:
            path = "/v1/chat/completions"

    import asyncio

    resp = asyncio.run(main._rate_limited(Req(), exc))  # type: ignore[arg-type]
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "60"
    body = json.loads(resp.body)
    assert body["error"]["type"] == "rate_limit_error"
    assert body["error"]["code"] == "rate_limit_exceeded"


async def test_official_openai_sdk_round_trip(client: TestClient) -> None:
    """The claim is "works with OpenAI clients", so drive the real SDK."""
    import httpx
    import openai

    transport = httpx.ASGITransport(app=client.app)
    async with httpx.AsyncClient(transport=transport) as http:
        sdk = openai.AsyncOpenAI(
            base_url="http://testserver/v1", api_key="unused", http_client=http, max_retries=0
        )
        ids = [m.id async for m in sdk.models.list()]
        assert ids == ["sme-auto", "sme-math", "sme-code", "sme-general"]

        done = await sdk.chat.completions.create(
            model="sme-auto", messages=[{"role": "user", "content": "Capital of Canada?"}]
        )
        assert done.choices[0].message.content == "Ottawa is the capital of Canada."
        assert done.usage is not None and done.usage.total_tokens > 0

        text, usage = "", None
        async for chunk in await sdk.chat.completions.create(
            model="sme-general",
            messages=[{"role": "user", "content": "Capital?"}],
            stream=True,
            stream_options={"include_usage": True},
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
            usage = chunk.usage or usage
        assert text == "Ottawa is the capital of Canada."
        assert usage is not None and usage.total_tokens > 0

        with pytest.raises(openai.NotFoundError):
            await sdk.chat.completions.create(
                model="gpt-4o", messages=[{"role": "user", "content": "x"}]
            )


def test_build_question_truncates_an_oversized_system_prompt_instead_of_dropping_it() -> None:
    from app.api.endpoints.openai_compat import TRUNCATED, ChatMessage, build_question
    from app.schemas.request import MAX_QUESTION_LEN

    folded = build_question(
        [
            ChatMessage(role="system", content="RULES " + "s" * 9000),
            ChatMessage(role="user", content="earlier"),
            ChatMessage(role="assistant", content="reply"),
            ChatMessage(role="user", content="final question?"),
        ]
    )
    assert folded is not None and len(folded) <= MAX_QUESTION_LEN
    assert folded.startswith("Instructions:\nRULES ") and TRUNCATED in folded
    assert folded.endswith("Question:\nfinal question?")


def test_build_question_is_linear_in_the_transcript() -> None:
    import time

    from app.api.endpoints.openai_compat import ChatMessage, build_question

    turns = [ChatMessage(role="user", content="x" * 500) for _ in range(20_000)]
    start = time.perf_counter()
    folded = build_question([*turns, ChatMessage(role="user", content="last?")])
    assert time.perf_counter() - start < 2.0  # the old re-render loop took minutes
    assert folded is not None and folded.endswith("last?")
