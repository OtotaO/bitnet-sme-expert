import json
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field

from .base import ExpertDomain

# /query and /collaborate are unauthenticated (rate-limited only), so an
# unbounded `question` is free memory amplification for any caller. 4 000
# characters is well past any real question and keeps the body small.
MAX_QUESTION_LEN = 4_000
MAX_JSON_CHARS = 16_000


def _bounded_json(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is not None and len(json.dumps(value, default=str)) > MAX_JSON_CHARS:
        raise ValueError(f"must serialize to at most {MAX_JSON_CHARS} characters")
    return value


# A free-form object from an unauthenticated caller, capped for the same reason.
BoundedJson = Annotated[dict[str, Any] | None, AfterValidator(_bounded_json)]


class QueryRequest(BaseModel):
    """Request model for querying an expert."""

    question: str = Field(
        ..., max_length=MAX_QUESTION_LEN, description="The question to ask the expert"
    )
    domain: ExpertDomain | None = Field(
        None, description="Specific expert domain to query (auto-detected if not provided)"
    )
    max_tokens: int | None = Field(
        None,
        ge=16,
        le=8192,
        description="Completion token cap for this request (omit for the expert's default)",
    )
    temperature: float | None = Field(
        None, ge=0.0, le=2.0, description="Sampling temperature (omit for the expert's default)"
    )
    top_p: float | None = Field(
        None, ge=0.0, le=1.0, description="Nucleus sampling parameter (omit for the default)"
    )
    context: BoundedJson = Field(None, description="Additional context for the expert to consider")


class CollaborateRequest(BaseModel):
    """Request model for collaborating with multiple experts."""

    question: str = Field(
        ..., max_length=MAX_QUESTION_LEN, description="The question to ask the experts"
    )
    domains: list[ExpertDomain] = Field(
        default_factory=list,
        description="List of expert domains to consult (all available experts if empty)",
    )
    max_tokens: int | None = Field(
        None,
        ge=16,
        le=8192,
        description="Completion token cap per expert (omit for the expert's default)",
    )
    temperature: float | None = Field(
        None, ge=0.0, le=2.0, description="Sampling temperature (omit for the expert's default)"
    )
    top_p: float | None = Field(
        None, ge=0.0, le=1.0, description="Nucleus sampling parameter (omit for the default)"
    )
    context: BoundedJson = Field(None, description="Additional context for the experts to consider")


class FeedbackRequest(BaseModel):
    """Request model for providing feedback on expert responses."""

    query_id: str = Field(
        ..., min_length=1, max_length=64, description="ID of the query being rated"
    )
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 to 5")
    feedback: str | None = Field(None, max_length=4_000, description="Detailed feedback")
    corrections: BoundedJson = Field(None, description="Corrections to the expert's response")
