"""Common schemas: domain enum, generic envelopes."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict


class ExpertDomain(StrEnum):
    """Domains that have an expert. Add a member together with its expert."""

    MATH = "math"
    CODE = "code"
    GENERAL = "general"


def unit_interval(value: Any, default: float = 0.0) -> float:
    """``value`` as a float clamped to 0-1; ``default`` if it is not a number.

    Confidences are written by a model, so they can be 95, NaN or prose.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else min(1.0, max(0.0, number))


class BaseResponse[T](BaseModel):
    """Standard envelope for API responses."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "success": True,
                "message": "Operation completed successfully",
                "data": None,
                "error": None,
            }
        }
    )

    success: bool = True
    message: str = "Operation completed successfully"
    data: T | None = None
    error: dict[str, Any] | None = None
