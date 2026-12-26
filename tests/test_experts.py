"""Smoke tests for DSPy-backed experts.

Real LM calls are out of scope here — those live under ``tests/eval/``. These
tests verify wiring: experts initialize, dispatch through DSPy with a stub LM,
and return the expected response envelope.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.dspy_modules.math_module import _try_fast_path
from app.experts.code_expert import CodeExpert
from app.experts.general_expert import GeneralExpert
from app.experts.math_expert import MathExpert
from app.schemas.base import ExpertDomain


@pytest.mark.parametrize(
    ("expression", "expected_prefix"),
    [
        ("2 + 2", "4"),
        ("What is 5 * 8?", "40"),
        ("Calculate (3 + 4) * 2", "14"),
    ],
)
def test_math_fast_path_handles_arithmetic(expression: str, expected_prefix: str) -> None:
    result = _try_fast_path(expression)
    assert result is not None
    assert result.startswith(expected_prefix)


def test_math_fast_path_returns_none_for_symbolic() -> None:
    assert _try_fast_path("Solve for x: 2x + 5 = 15") is None
    assert _try_fast_path("What is the derivative of x^2?") is None


@pytest.mark.asyncio
async def test_math_expert_initialization() -> None:
    expert = MathExpert({"name": "Math Expert", "domain": ExpertDomain.MATH})
    assert not expert.initialized
    await expert.initialize()
    assert expert.initialized
    assert expert.domain == ExpertDomain.MATH


@pytest.mark.asyncio
async def test_math_expert_uses_fast_path_without_lm() -> None:
    """The arithmetic fast-path should answer without ever touching the LM."""
    expert = MathExpert({"name": "Math Expert", "domain": ExpertDomain.MATH})
    await expert.initialize()
    result = await expert.generate("What is 5 * 8?", context={})
    assert "40" in result["response"]
    assert result["metadata"]["domain"] == "math"


@pytest.mark.asyncio
async def test_code_expert_initialization() -> None:
    expert = CodeExpert({"name": "Code Expert", "domain": ExpertDomain.CODE})
    await expert.initialize()
    assert expert.initialized
    assert expert.domain == ExpertDomain.CODE


@pytest.mark.asyncio
async def test_general_expert_initialization() -> None:
    expert = GeneralExpert({"name": "General Expert", "domain": ExpertDomain.GENERAL})
    await expert.initialize()
    assert expert.initialized
    assert expert.domain == ExpertDomain.GENERAL


@pytest.mark.asyncio
async def test_code_expert_infers_language() -> None:
    """The CodeProgram should infer 'python' as a sensible default."""
    from app.dspy_modules.code_module import _infer_language

    assert _infer_language("write a python function") == "python"
    assert _infer_language("how do I write a select statement in postgres") == "sql"
    assert _infer_language("explain this rust trait") == "rust"
    assert _infer_language("explain garbage collection") == "python"  # default


def test_code_program_default_uses_chain_of_thought(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no CODE_SANDBOX_ENABLED env var, the program uses ChainOfThought."""
    monkeypatch.delenv("CODE_SANDBOX_ENABLED", raising=False)
    from app.dspy_modules.code_module import CodeProgram

    program = CodeProgram()
    assert program.cot is not None
    assert program.react is None


def test_code_program_sandbox_mode_activates_react(monkeypatch: pytest.MonkeyPatch) -> None:
    """CODE_SANDBOX_ENABLED=1 wires up the dspy.ReAct predictor."""
    monkeypatch.setenv("CODE_SANDBOX_ENABLED", "1")
    from app.dspy_modules.code_module import CodeProgram

    program = CodeProgram()
    assert program.react is not None
    assert program.cot is not None


def test_python_exec_returns_error_string_on_failure() -> None:
    """The sandbox tool must surface errors as text — never raise into ReAct."""
    from app.dspy_modules.code_module import _python_exec

    out = _python_exec("raise ValueError('boom')")
    assert out.startswith("[execution error]") or "ValueError" in out


def test_python_exec_kills_a_snippet_that_never_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    """DSPy's interpreter has no timeout; ``while True`` held a worker forever."""
    import subprocess
    import sys

    import dspy

    from app.dspy_modules.code_module import _python_exec

    class Hanging:
        deno_process: subprocess.Popen[bytes] | None = None

        def __enter__(self) -> Hanging:
            return self

        def __exit__(self, *_: object) -> None: ...

        def __call__(self, _code: str) -> str:
            self.deno_process = subprocess.Popen([sys.executable, "-c", "while True: pass"])
            self.deno_process.wait()  # returns only if somebody kills it
            raise RuntimeError("sandbox process died")

    monkeypatch.setattr(dspy, "PythonInterpreter", Hanging)
    monkeypatch.setenv("CODE_SANDBOX_TIMEOUT_S", "1")
    assert _python_exec("while True: pass") == "[execution error] timed out after 1s"


async def test_broken_compiled_program_falls_back_to_the_raw_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A load that fails halfway must not leave a half-replaced program behind."""
    import dspy

    from app.experts import GeneralExpert, base_expert

    (tmp_path / "general.json").write_text("{}")
    monkeypatch.setattr(base_expert, "COMPILED_DIR", tmp_path)

    def half_load(self: dspy.Module, _path: str) -> None:
        self.predict = None
        raise ValueError("corrupt")

    monkeypatch.setattr(dspy.Module, "load", half_load)
    expert = GeneralExpert()
    await expert.initialize()
    assert expert._raw_program is not None
    assert expert._raw_program.predict is not None


async def test_one_broken_expert_is_logged_and_does_not_stop_the_rest(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.bootstrap import register_experts
    from app.experts import CodeExpert
    from app.services.expert_service import ExpertService

    def broken(_self: CodeExpert) -> None:
        raise RuntimeError("no such program")

    monkeypatch.setattr(CodeExpert, "_build_program", broken)
    service = ExpertService()
    await register_experts(service)
    await service.initialize()
    assert len(await service.get_all_experts()) == 2
    assert "expert.init.failed" in caplog.text


def test_expert_output_accepts_minimal_payload() -> None:
    """Only ``response`` is required; everything else has a sensible default."""
    from app.schemas.response import ExpertOutput

    out = ExpertOutput.model_validate({"response": "hello"})
    assert out.response == "hello"
    assert out.confidence == 1.0
    assert out.tokens_used == 0
    assert out.sources == []
    assert out.metadata == {}


def test_expert_output_rejects_invalid_confidence() -> None:
    """Confidence is clamped to [0.0, 1.0]; validation must reject out-of-range."""
    import pytest as _pytest
    from pydantic import ValidationError

    from app.schemas.response import ExpertOutput

    with _pytest.raises(ValidationError):
        ExpertOutput.model_validate({"response": "x", "confidence": 1.5})
    with _pytest.raises(ValidationError):
        ExpertOutput.model_validate({"response": "x", "confidence": -0.1})


def test_typed_ops_response_models_construct() -> None:
    """The new ops-endpoint response models should construct without args
    where they have defaults, and round-trip a JSON dump cleanly."""
    from app.schemas.response import (
        HealthCheckResponse,
        LivenessResponse,
        ReadinessResponse,
        RootInfoResponse,
    )

    RootInfoResponse(name="x", version="1.0", environment="dev").model_dump_json()
    HealthCheckResponse(version="1.0").model_dump_json()
    LivenessResponse(service="x").model_dump_json()
    ReadinessResponse(status="ok").model_dump_json()


def test_sandbox_does_not_wait_for_a_process_that_will_not_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The time limit used to end with the answer, before an unbounded shutdown."""
    import subprocess
    import sys

    import dspy

    from app.dspy_modules.code_module import _python_exec

    class Lingering:
        def __enter__(self) -> Lingering:
            self.deno_process = subprocess.Popen([sys.executable, "-c", "while True: pass"])
            return self

        def __exit__(self, *_: object) -> None:
            self.deno_process.wait(timeout=5)  # DSPy waits here without a timeout

        def __call__(self, _code: str) -> str:
            return "42"

    monkeypatch.setattr(dspy, "PythonInterpreter", Lingering)
    assert _python_exec("print(42)") == "42"


def test_every_registered_expert_class_is_created() -> None:
    """The guide says registering is enough; three domains were hard-coded."""
    import inspect

    from app import bootstrap

    assert "service._expert_classes" in inspect.getsource(bootstrap.register_experts)
