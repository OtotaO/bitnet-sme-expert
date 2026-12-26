"""OpenAI-compatible surface: ``/v1/models`` and ``/v1/chat/completions``.

Lets any OpenAI-SDK client (the ``openai`` package, LiteLLM, Open WebUI, an IDE
plugin, another DSPy program) use the experts by pointing ``base_url`` at this
service — the same slot this project uses to consume *its* providers.

The "models" are the experts::

    sme-auto      route with the DSPy router, then answer
    sme-math      MathProgram   (ReAct + sympy)
    sme-code      CodeProgram
    sme-general   GeneralProgram

Scope, stated plainly: this implements text chat completions (streaming and
non-streaming) and token usage. Tool calls, ``n > 1``, logprobs and multimodal
parts are not implemented (``n > 1`` is an error, not silently one choice). The experts are single-question programs, so a
multi-turn ``messages`` array is folded into one prompt (system text and prior
turns are prepended as context to the final user message); it is not a native
chat loop.

Same access posture as ``/api/v1/query``: rate-limited, and public unless
``REQUIRE_AUTH_FOR_QUERIES`` is on (then the API key is a JWT).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.api.endpoints.core import SSE_HEADERS
from app.auth import require_query_access
from app.limiter import limiter, rate_limit_string
from app.schemas.base import ExpertDomain
from app.schemas.request import MAX_QUESTION_LEN, QueryRequest
from app.services.expert_service import ExpertService, get_expert_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["OpenAI-compatible"])

MAX_MESSAGES = 256
MAX_TRANSCRIPT_CHARS = 200_000  # total text accepted across all messages
MIN_TOKENS, MAX_TOKENS = 16, 8192  # the bounds QueryRequest enforces
TRUNCATED = " [truncated]"

AUTO_MODEL = "sme-auto"
MODELS: dict[str, ExpertDomain | None] = {
    AUTO_MODEL: None,
    **{f"sme-{d.value}": d for d in (ExpertDomain.MATH, ExpertDomain.CODE, ExpertDomain.GENERAL)},
}


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None

    def text(self) -> str:
        """Flatten ``content`` to text; non-text parts are dropped."""
        if isinstance(self.content, str):
            return self.content
        if not self.content:
            return ""
        return "".join(
            str(part.get("text", "")) for part in self.content if part.get("type") == "text"
        )


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # tolerate the long tail of OpenAI params

    model: str
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=MAX_MESSAGES)
    stream: bool = False
    stream_options: StreamOptions | None = None
    # Any positive cap is accepted, as OpenAI does (clients probe with 1, or ask
    # for far more than we serve); it is clamped to the range the experts support.
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, ge=0.0, le=1.0)
    n: int | None = Field(None, ge=1, le=1)


def openai_error(
    status_code: int,
    message: str,
    code: str,
    kind: str = "invalid_request_error",
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """An error response in the shape OpenAI clients parse."""
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": kind, "param": None, "code": code}},
        headers=headers,
    )


def build_question(messages: list[ChatMessage]) -> str | None:
    """Fold a chat transcript into the single question an expert answers.

    Returns ``None`` when there is no non-empty user message to answer. The
    final user message is always kept whole. If the rest does not fit the
    question cap, the oldest turns are dropped first; a system prompt too long
    to fit is truncated (and marked) rather than dropped, since it usually
    carries the instructions that matter most. Runs in one pass over the input.
    """
    last_user = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"), None
    )
    if last_user is None:
        return None
    question = messages[last_user].text().strip()
    if not question:
        return None

    system = "\n".join(
        t for m in messages if m.role in ("system", "developer") and (t := m.text().strip())
    )
    turns = [
        f"{m.role}: {t}"
        for m in messages[:last_user]
        if m.role in ("user", "assistant") and (t := m.text().strip())
    ]
    if not system and not turns:
        return question

    sys_head, turns_head, question_head, sep = (
        "Instructions:\n",
        "Conversation so far:\n",
        "Question:\n",
        "\n\n",
    )
    budget = MAX_QUESTION_LEN - len(question_head) - len(question)
    parts: list[str] = []

    if system:
        room = budget - len(sys_head) - len(sep)
        if len(system) > room:
            keep = room - len(TRUNCATED)
            system = system[:keep] + TRUNCATED if keep > 0 else ""
        if system:
            parts.append(sys_head + system)
            budget -= len(sys_head) + len(system) + len(sep)

    kept: list[str] = []
    room = budget - len(turns_head) - len(sep)
    for turn in reversed(turns):  # newest first; stop at the first that won't fit
        cost = len(turn) + (1 if kept else 0)
        if cost > room:
            break
        kept.append(turn)
        room -= cost
    if kept:
        parts.append(turns_head + "\n".join(reversed(kept)))

    parts.append(question_head + question)
    return sep.join(parts) if len(parts) > 1 else question


def _usage(result: dict[str, Any]) -> dict[str, int]:
    usage = result.get("metadata", {}).get("usage") or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
    }


@router.get("/models", summary="List the experts as OpenAI models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": 0, "owned_by": "dspy-sme-expert"}
            for mid in MODELS
        ],
    }


def _reject(body: ChatCompletionRequest, question: str | None) -> JSONResponse | None:
    """Return the OpenAI-shaped error for an unservable request, else None."""
    if body.model not in MODELS:
        return openai_error(
            404,
            f"The model {body.model!r} does not exist. Available: {', '.join(MODELS)}.",
            "model_not_found",
        )
    if sum(len(m.text()) for m in body.messages) > MAX_TRANSCRIPT_CHARS:
        return openai_error(
            400,
            f"messages exceed the {MAX_TRANSCRIPT_CHARS}-character limit.",
            "context_length_exceeded",
        )
    if question is None:
        return openai_error(
            400, "messages must contain a non-empty user message.", "invalid_messages"
        )
    if len(question) > MAX_QUESTION_LEN:
        return openai_error(
            400,
            f"The final user message exceeds the {MAX_QUESTION_LEN}-character limit.",
            "context_length_exceeded",
        )
    return None


@router.post(
    "/chat/completions",
    dependencies=[Depends(require_query_access)],
    summary="OpenAI-compatible chat completion",
    response_model=None,
)
@limiter.limit(rate_limit_string)
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    expert_service: ExpertService = Depends(get_expert_service),
) -> Any:
    question = build_question(body.messages)
    rejection = _reject(body, question)
    if rejection is not None:
        return rejection
    assert question is not None

    cap = body.max_completion_tokens or body.max_tokens
    try:
        query = QueryRequest(
            question=question,
            domain=MODELS[body.model],
            max_tokens=None if cap is None else min(max(cap, MIN_TOKENS), MAX_TOKENS),
            temperature=body.temperature,
            top_p=body.top_p,
        )
    except ValidationError:  # e.g. half an emoji, from a client that cut a string
        return openai_error(400, "The messages are not valid text.", "invalid_messages")
    try:
        expert, domain, _confidence = await expert_service.select_expert(question, query.domain)
    except LookupError as exc:
        return openai_error(503, str(exc), "no_experts_available", kind="server_error")
    except Exception as exc:
        # `sme-auto` routes with an LM call, which can fail like any other.
        logger.exception("chat.completions.routing_failed")
        return openai_error(
            502,
            f"Upstream model error ({type(exc).__name__}).",
            "upstream_error",
            kind="server_error",
        )

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    base = {"id": completion_id, "created": created, "model": body.model}

    if not body.stream:
        try:
            result = await expert_service.query_expert(expert_id=expert.id, request=query)
        except Exception as exc:
            logger.exception("chat.completions.failed", extra={"completion_id": completion_id})
            return openai_error(
                502,
                f"Upstream model error ({type(exc).__name__}).",
                "upstream_error",
                kind="server_error",
            )
        return {
            **base,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.get("response", "")},
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "usage": _usage(result),
            "system_fingerprint": f"sme-{domain.value}",
        }

    include_usage = bool(body.stream_options and body.stream_options.include_usage)

    def frame(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        chunk = {
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(chunk)}\n\n"

    async def events() -> AsyncIterator[str]:
        yield frame({"role": "assistant", "content": ""})
        try:
            async for event in expert_service.stream_expert(expert.id, query):
                if event["type"] == "delta":
                    yield frame({"content": event["text"]})
                    continue
                yield frame({}, finish_reason="stop")
                if include_usage:
                    usage_chunk = {
                        **base,
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": _usage(event["result"]),
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
        except Exception as exc:
            logger.exception(
                "chat.completions.stream_failed", extra={"completion_id": completion_id}
            )
            err = {
                "error": {
                    "message": f"Upstream model error ({type(exc).__name__}).",
                    "type": "server_error",
                    "param": None,
                    "code": "upstream_error",
                }
            }
            yield f"data: {json.dumps(err)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)
