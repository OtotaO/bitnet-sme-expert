"""End-to-end DSPy evaluation against gold sets.

Run with ``RUN_EVAL=1 pytest tests/eval``. Requires provider API keys. The
metrics here are the cheap, deterministic ones — sympy equality for math, token
containment for code, word-anchored needle matching for general. The stricter
graders live next door: ``exec.py`` (runs the generated code against assertions)
and ``judge.py`` (LLM-as-judge for general).
"""

from __future__ import annotations

import re

import dspy
import pytest

from app.dspy_modules import CodeProgram, GeneralProgram, MathProgram
from app.llm import configure_dspy


@pytest.fixture(scope="module", autouse=True)
def _dspy_configured() -> None:
    configure_dspy(enable_mlflow=False)


# ---------------------------------------------------------------------------
# Score scaling
# ---------------------------------------------------------------------------


def to_fraction(raw_score: float) -> float:
    """Normalize a ``dspy.Evaluate`` result to a 0-1 fraction.

    ``dspy.Evaluate`` reports the average metric as a 0-100 *percentage* (e.g.
    ``73.33`` for 11/15). Thresholds in this repo are expressed as fractions
    (math/code = 0.6, general = 0.7), so the raw score must be divided by 100
    before any ``score >= threshold`` comparison — otherwise the gate compares
    a percentage against a fraction and passes for essentially any score.
    """
    return float(raw_score) / 100.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def math_metric(example: dspy.Example, prediction: dspy.Prediction, *_, **__) -> float:
    """1.0 if the predicted answer sympy-equals the gold answer."""
    import sympy

    from app.dspy_modules.math_module import _reject_reason

    raw = str(getattr(prediction, "answer", "")).strip()
    normalized = raw.replace("^", "**")
    # Model output is untrusted. The expressions the serving guard refuses
    # (power towers, oversized input) must not be sympified here either: this
    # runs in-process, and a hang fails the eval by timeout rather than by score.
    if _reject_reason(normalized):
        return 0.0
    try:
        pred = sympy.sympify(normalized)
        gold = sympy.sympify(str(example.answer).replace("^", "**"))
        return 1.0 if sympy.simplify(pred - gold) == 0 else 0.0
    except (sympy.SympifyError, TypeError, ValueError):
        return float(raw == str(example.answer).strip())


def code_metric(example: dspy.Example, prediction: dspy.Prediction, *_, **__) -> float:
    """1.0 if the generated code contains every required substring."""
    code = str(getattr(prediction, "code", ""))
    needles = example.must_contain  # type: ignore[attr-defined]
    return float(all(needle in code for needle in needles))


def needle_in(needle: str, text: str) -> bool:
    """Whether ``needle`` occurs in ``text`` as a word, not as a stray substring.

    Plain substring matching false-positives badly on short needles: ``"Ag"``
    is inside "im**ag**e", ``"6"`` inside "1**6**00". So:

    * short (<= 3 chars) or numeric needles must match as a whole token, and a
      short needle containing an uppercase letter (a chemical symbol such as
      ``Ag``) is matched case-sensitively;
    * longer needles must start at a word boundary but may be a stem
      (``mitochond`` matches "mitochondria"), case-insensitively.
    """
    numeric = needle.replace(",", "").replace(".", "").isdigit()
    short = len(needle) <= 3
    pattern = r"(?<![A-Za-z0-9])" + re.escape(needle)
    if short or numeric:
        pattern += r"(?![A-Za-z0-9])"
    if numeric:
        pattern = r"(?<![0-9][.,])" + pattern + r"(?![.,][0-9])"
    flags = 0 if (short and not numeric and needle != needle.lower()) else re.IGNORECASE
    return re.search(pattern, text, flags) is not None


def general_metric(example: dspy.Example, prediction: dspy.Prediction, *_, **__) -> float:
    """1.0 if any gold needle appears in the answer (see :func:`needle_in`)."""
    answer = str(getattr(prediction, "answer", ""))
    needles = example.must_contain  # type: ignore[attr-defined]
    return float(any(needle_in(needle, answer) for needle in needles))


# ---------------------------------------------------------------------------
# Tests — guarded by RUN_EVAL=1 in conftest.
# ---------------------------------------------------------------------------


def test_math_baseline(math_examples) -> None:
    program = MathProgram()
    evaluator = dspy.Evaluate(devset=math_examples, num_threads=4, display_progress=True)
    score = to_fraction(evaluator(program, metric=math_metric))
    print(f"\nMathProgram baseline (holdout): {score:.2f}")
    assert score >= 0.6, f"baseline math score too low: {score}"


def test_code_baseline(code_examples) -> None:
    program = CodeProgram()
    evaluator = dspy.Evaluate(devset=code_examples, num_threads=4, display_progress=True)
    score = to_fraction(evaluator(program, metric=code_metric))
    print(f"\nCodeProgram baseline (holdout): {score:.2f}")
    assert score >= 0.6, f"baseline code score too low: {score}"


def test_code_exec_baseline() -> None:
    """Execution-graded code baseline. Runs model-written code: RUN_CODE_EXEC=1."""
    import os

    if os.environ.get("RUN_CODE_EXEC") != "1":
        pytest.skip("executes model-written code; set RUN_CODE_EXEC=1 to run")
    from tests.eval.exec import code_exec_metric
    from tests.eval.loader import load_split

    program = CodeProgram()
    evaluator = dspy.Evaluate(
        devset=load_split("code_exec", "holdout"), num_threads=4, display_progress=True
    )
    score = to_fraction(evaluator(program, metric=code_exec_metric))
    print(f"\nCodeProgram exec baseline (holdout): {score:.2f}")
    assert score >= 0.6, f"baseline code exec score too low: {score}"


def test_general_baseline(general_examples) -> None:
    program = GeneralProgram()
    evaluator = dspy.Evaluate(devset=general_examples, num_threads=4, display_progress=True)
    score = to_fraction(evaluator(program, metric=general_metric))
    print(f"\nGeneralProgram baseline (holdout): {score:.2f}")
    assert score >= 0.7, f"baseline general score too low: {score}"
