"""Core API endpoints: query, collaborate, list experts, feedback."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.auth import require_query_access
from app.config import settings
from app.core.exceptions import UpstreamModelException, is_upstream_error
from app.database import get_db_session
from app.limiter import limiter, rate_limit_string
from app.models.expert import BaseExpert
from app.models.feedback import Feedback
from app.observability import get_request_id
from app.schemas.base import BaseResponse, ExpertDomain, unit_interval
from app.schemas.request import CollaborateRequest, FeedbackRequest, QueryRequest
from app.schemas.response import (
    CollaborateResponse,
    ExpertInfo,
    ExpertResponse,
    ListExpertsResponse,
    QueryResponse,
)
from app.services.expert_service import ExpertService, get_expert_service

logger = logging.getLogger(__name__)
router = APIRouter()


# Stop proxies (nginx et al.) from buffering the event stream.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _now() -> datetime:
    return datetime.now(UTC)


async def _select(
    service: ExpertService, body: QueryRequest
) -> tuple[BaseExpert, ExpertDomain, float]:
    """Pick the expert, translating "none available" and router failures to HTTP."""
    if not body.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty",
        )
    try:
        return await service.select_expert(body.question, body.domain)
    except LookupError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        if is_upstream_error(exc):
            logger.exception("query.routing_failed")
            raise UpstreamModelException(exc) from exc
        raise


def _expert_response(
    expert: BaseExpert,
    result: dict[str, Any],
    *,
    processing_time: float,
    routed_domain: ExpertDomain,
    routing_confidence: float,
) -> ExpertResponse:
    metadata = result.get("metadata", {})
    return ExpertResponse(
        expert_id=expert.id,
        expert_name=expert.name,
        domain=expert.domain,
        response=result.get("response", ""),
        confidence=unit_interval(metadata.get("confidence", routing_confidence)),
        model=metadata.get("model", "unknown"),
        tokens_used=int(result.get("tokens_used", 0) or 0),
        processing_time=processing_time,
        metadata={
            **metadata,
            "routed_domain": routed_domain.value,
            "routing_confidence": routing_confidence,
        },
        sources=result.get("sources", []),
    )


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.get(
    "/health",
    response_model=BaseResponse,
    summary="Health check",
    tags=["System"],
)
async def health_check() -> BaseResponse[None]:
    return BaseResponse(success=True, message="API is running")


@router.get(
    "/experts",
    response_model=ListExpertsResponse,
    summary="List available experts",
    tags=["Experts"],
)
async def list_experts(
    expert_service: ExpertService = Depends(get_expert_service),
) -> ListExpertsResponse:
    experts = await expert_service.list_experts()
    return ListExpertsResponse(
        success=True,
        message=f"Found {len(experts)} experts",
        count=len(experts),
        data=[
            ExpertInfo(
                id=e["id"],
                name=e["name"],
                domain=ExpertDomain(e["domain"]),
                description=e["description"],
                model=e["model"],
                version=settings.API_VERSION,
                is_custom=e.get("is_custom", False),
                metadata=e.get("metadata", {}),
            )
            for e in experts
        ],
    )


@router.post(
    "/query",
    dependencies=[Depends(require_query_access)],
    response_model=QueryResponse,
    summary="Query an expert",
    tags=["Query"],
)
@limiter.limit(rate_limit_string)
async def query_expert(
    request: Request,
    body: QueryRequest,
    expert_service: ExpertService = Depends(get_expert_service),
) -> QueryResponse:
    query_id = f"qry_{uuid.uuid4().hex[:12]}"
    start = _now()
    expert, domain, confidence = await _select(expert_service, body)
    try:
        result = await expert_service.query_expert(
            expert_id=expert.id, request=body, context=body.context
        )
    except Exception as exc:
        if is_upstream_error(exc):  # already logged by the service
            raise UpstreamModelException(exc) from exc
        raise

    return QueryResponse(
        success=True,
        message="Query processed successfully",
        query_id=query_id,
        data=_expert_response(
            expert,
            result,
            processing_time=(_now() - start).total_seconds(),
            routed_domain=domain,
            routing_confidence=confidence,
        ),
    )


@router.post(
    "/query/stream",
    dependencies=[Depends(require_query_access)],
    summary="Query an expert, streaming the answer as Server-Sent Events",
    tags=["Query"],
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
@limiter.limit(rate_limit_string)
async def query_expert_stream(
    request: Request,
    body: QueryRequest,
    expert_service: ExpertService = Depends(get_expert_service),
) -> StreamingResponse:
    """Same contract as ``/query``, delivered incrementally.

    Events: ``meta`` (query id + routing, sent before any model output),
    ``delta`` (``{"text": ...}`` — concatenate for the answer), ``done`` (the full
    ``ExpertResponse``), or ``error``.
    """
    query_id = f"qry_{uuid.uuid4().hex[:12]}"
    expert, domain, confidence = await _select(expert_service, body)

    async def events() -> AsyncIterator[str]:
        start = _now()
        yield sse(
            "meta",
            {
                "query_id": query_id,
                "expert_id": expert.id,
                "expert_name": expert.name,
                "domain": expert.domain.value,
                "routing_confidence": confidence,
            },
        )
        try:
            async for event in expert_service.stream_expert(expert.id, body):
                if event["type"] == "delta":
                    yield sse("delta", {"text": event["text"]})
                    continue
                payload = _expert_response(
                    expert,
                    event["result"],
                    processing_time=(_now() - start).total_seconds(),
                    routed_domain=domain,
                    routing_confidence=confidence,
                )
                yield sse("done", {"query_id": query_id, "data": payload.model_dump(mode="json")})
        except Exception as exc:
            # Headers are already sent, so the failure has to travel in-band.
            logger.exception("query.stream.failed", extra={"query_id": query_id})
            yield sse("error", {"query_id": query_id, "error": type(exc).__name__})

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post(
    "/collaborate",
    dependencies=[Depends(require_query_access)],
    response_model=CollaborateResponse,
    summary="Collaborate with multiple experts",
    tags=["Collaboration"],
)
@limiter.limit(rate_limit_string)
async def collaborate(
    request: Request,
    body: CollaborateRequest,
    expert_service: ExpertService = Depends(get_expert_service),
) -> CollaborateResponse:
    query_id = f"col_{uuid.uuid4().hex[:12]}"
    start = _now()

    if not body.question.strip():
        raise HTTPException(422, detail="Question cannot be empty")
    try:
        raw = await expert_service.collaborate(body, context=body.context)
    except LookupError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    successful: dict[str, ExpertResponse] = {}
    for expert_id, payload in raw.items():
        if not payload.get("success"):
            continue
        expert = await expert_service.get_expert(expert_id)
        # The caller named the domains, so there is no routing uncertainty.
        successful[expert_id] = _expert_response(
            expert,
            payload,
            processing_time=float(payload.get("metadata", {}).get("processing_time") or 0.0),
            routed_domain=expert.domain,
            routing_confidence=1.0,
        )

    processing_time = (_now() - start).total_seconds()
    failed = {k: v.get("error") for k, v in raw.items() if not v.get("success")}
    summary = f"{len(successful)}/{len(raw)} experts responded in {processing_time:.2f}s"
    return CollaborateResponse(
        success=bool(successful),
        message=f"Collaboration completed with {len(successful)} experts",
        query_id=query_id,
        data=successful,
        summary=summary,
        error={"failed": failed} if failed else None,
    )


@router.post(
    "/feedback",
    response_model=BaseResponse,
    summary="Provide feedback",
    tags=["Feedback"],
)
@limiter.limit(rate_limit_string)
def submit_feedback(
    request: Request,
    body: FeedbackRequest,
    db: Session = Depends(get_db_session),
) -> BaseResponse[None]:
    """Store a rating. Not ``async``: the session blocks, so it runs in the threadpool."""
    request_id = get_request_id()
    row = Feedback(
        query_id=body.query_id,
        rating=body.rating,
        feedback=body.feedback,
        corrections=body.corrections,
        request_id=None if request_id == "-" else request_id,
    )
    db.add(row)
    db.commit()
    logger.info(
        "feedback.persisted",
        extra={"feedback_id": row.id, "query_id": body.query_id, "rating": body.rating},
    )
    return BaseResponse(success=True, message="Feedback received, thank you!")
