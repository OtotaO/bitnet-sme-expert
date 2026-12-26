"""General expert — backed by ``GeneralProgram`` (ChainOfThought, or ReAct with RAG)."""

from __future__ import annotations

from typing import Any

import dspy

from ..dspy_modules import GeneralProgram
from ..schemas.base import ExpertDomain, unit_interval
from .base_expert import DSPyExpert


class GeneralExpert(DSPyExpert):
    """Answer general-knowledge questions with a self-rated confidence."""

    DOMAIN = ExpertDomain.GENERAL
    LM_ROLE = "general"

    def _build_program(self) -> dspy.Module:
        return GeneralProgram()

    def _format_prediction(self, prediction: dspy.Prediction) -> dict[str, Any]:
        answer = getattr(prediction, "answer", "")
        return {
            "response": answer,
            "metadata": {"confidence": unit_interval(getattr(prediction, "confidence", None))},
            "sources": getattr(prediction, "sources", None) or [],
        }
