"""Code expert — backed by ``CodeProgram`` (ChainOfThought)."""

from __future__ import annotations

import re
from typing import Any

import dspy

from ..dspy_modules import CodeProgram
from ..dspy_modules.code_module import _infer_language
from ..schemas.base import ExpertDomain
from .base_expert import DSPyExpert

# ``context.language`` goes into the prompt and the Markdown fence.
_LANGUAGE = re.compile(r"[A-Za-z0-9+#.-]{1,32}")


class CodeExpert(DSPyExpert):
    """Generate, explain, debug, and refactor code."""

    DOMAIN = ExpertDomain.CODE
    LM_ROLE = "code"
    STREAM_FIELDS = ("explanation", "code")
    UNFENCE_FIELDS = ("code",)

    def _build_program(self) -> dspy.Module:
        return CodeProgram()

    def _program_inputs(self, input_text: str, context: dict[str, Any]) -> dict[str, Any]:
        language = (context or {}).get("language")
        if not isinstance(language, str) or not _LANGUAGE.fullmatch(language):
            language = _infer_language(input_text)
        return {"request": input_text, "language": language}

    def _stream_wrap(self, field: str, inputs: dict[str, Any]) -> tuple[str, str]:
        if field == "code":
            return (f"\n\n```{inputs['language']}\n", "\n```")
        return ("", "")

    def _format_prediction(self, prediction: dspy.Prediction) -> dict[str, Any]:
        explanation = getattr(prediction, "explanation", "")
        code = getattr(prediction, "code", "")
        language = getattr(prediction, "language", None) or "python"
        parts: list[str] = []
        if explanation:
            parts.append(explanation)
        if code:
            parts.append(f"```{language}\n{code}\n```")
        return {
            "response": "\n\n".join(parts) or "(empty response)",
            "metadata": {"language": language, "code": code, "explanation": explanation},
        }
