"""Training job models — Pydantic v2."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _now() -> datetime:
    return datetime.now(UTC)


class TrainingStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingJob(BaseModel):
    """Represents a training job."""

    model_config = ConfigDict(use_enum_values=True)

    id: str
    status: TrainingStatus = TrainingStatus.PENDING
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] | None = None
    progress: float | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=_now)
    start_time: datetime | None = None
    end_time: datetime | None = None
