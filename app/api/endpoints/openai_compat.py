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
parts are not implemented. The experts are single-question programs, so a
multi-turn ``messages`` array is folded into one prompt (system text and prior
turns are prepended as context to the final user message); it is not a native
chat loop.

Same access posture as ``/api/v1/query``: rate-limited, no role required.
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
from pydantic import BaseModel, ConfigDict, Field

from app.api.endpoints.core import SSE_HEADERS
from app.config import settings
from app.limiter import limiter
from app.schemas.base import ExpertDomain
from app.schemas.request import MAX_QUESTION_LEN, QueryRequest
from app.services.expert_service import ExpertService, get_expert_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["OpenAI-compatible"])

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
    messages: list[ChatMessage] = Field(..., min_length=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_tokens: int | None = Field(None, ge=16, le=8192)
    max_completion_tokens: int | None = Field(None, ge=16, le=8192)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, ge=0.0, le=1.0)


def _error(status_code: int, message: str, code: str, kind: str = "invalid_request_error") -> Any:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": kind, "param": None, "code": code}},
    )


def build_question(messages: list[ChatMessage]) -> str | None:
    """Fold a chat transcript into the single question an expert answers.

    Returns ``None`` when there is no non-empty user message to answer. Older
    turns are dropped first if the folded prompt would exceed the question cap.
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

    def render(kept: list[str]) -> str:
        parts = []
        if system:
            parts.append(f"Instructions:\n{system}")
        if kept:
            parts.append("Conversation so far:\n" + "\n".join(kept))
        parts.append(f"Question:\n{question}")
        return "\n\n".join(parts)

    while turns and len(render(turns)) > MAX_QUESTION_LEN:
        turns.pop(0)
    folded = render(turns)
    return folded if len(folded) <= MAX_QUESTION_LEN else question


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


@router.post("/chat/completions", summary="OpenAI-compatible chat completion", response_model=None)
@limiter.limit(settings.RATE_LIMIT)
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    expert_service: ExpertService = Depends(get_expert_service),
) -> Any:
    if body.model not in MODELS:
        return _error(
            404,
            f"The model {body.model!r} does not exist. Available: {', '.join(MODELS)}.",
            "model_not_found",
        )
    question = build_question(body.messages)
    if question is None:
        return _error(400, "messages must contain a non-empty user message.", "invalid_messages")
    if len(question) > MAX_QUESTION_LEN:
        return _error(
            400,
            f"The final user message exceeds the {MAX_QUESTION_LEN}-character limit.",
            "context_length_exceeded",
        )

    query = QueryRequest(
        question=question,
        domain=MODELS[body.model],
        max_tokens=body.max_completion_tokens or body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
    )
    try:
        expert, domain, _confidence = await expert_service.select_expert(question, query.domain)
    except LookupError as exc:
        return _error(503, str(exc), "no_experts_available", kind="server_error")

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    base = {"id": completion_id, "created": created, "model": body.model}

    if not body.stream:
        try:
            result = await expert_service.query_expert(expert_id=expert.id, request=query)
        except Exception as exc:
            logger.exception("chat.completions.failed", extra={"completion_id": completion_id})
            return _error(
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
