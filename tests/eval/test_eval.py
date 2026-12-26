"""End-to-end DSPy evaluation against gold sets.

Run with ``RUN_EVAL=1 pytest tests/eval``. Requires provider API keys. The
metrics here are the cheap, deterministic ones — sympy equality for math, token
containment for code, word-anchored needle matching for general. The stricter
graders live next door: ``exec.py`` (runs the generated code against assertions)
and ``judge.py`` (LLM-as-judge for general).
"""

from __future__ import annotations

import os
import re

import dspy
import pytest

from app.llm import configure_dspy, reset_caches

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def math_metric(example: dspy.Example, prediction: dspy.Prediction, *_, **__) -> float:
    """1.0 if the predicted answer sympy-equals the gold answer.

    Model output is untrusted, and ``sympify`` is ``eval``, so the comparison runs
    through the serving path: the allowlisted parser, in a killable worker.
    """
    from app.dspy_modules.math_worker import pool

    raw = str(getattr(prediction, "answer", "")).strip()
    gold = str(example.answer).strip()
    reply = pool.run("equivalent", left=raw, right=gold)
    if "error" in reply:  # not an expression: compare as text
        return float(raw == gold)
    return float(reply.get("ok") == "true")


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


@pytest.mark.parametrize("domain", ["math", "code", "general"])
def test_baseline(domain: str) -> None:
    _check_baseline(domain)


def test_code_exec_baseline() -> None:
    """Execution-graded code baseline. Runs model-written code: RUN_CODE_EXEC=1."""
    if os.environ.get("RUN_CODE_EXEC") != "1":
        pytest.skip("executes model-written code; set RUN_CODE_EXEC=1 to run")
    _check_baseline("code", grader="exec")


def _check_baseline(domain: str, grader: str | None = None) -> None:
    """Score a domain with the CI gate's own code, so the two cannot disagree."""
    from scripts import run_eval

    run_eval._pin_temperature(0.0)
    run_eval.disable_fallbacks()
    reset_caches()
    configure_dspy(enable_mlflow=False)
    result = run_eval.run_domain(
        domain, run_eval.DEFAULT_THRESHOLDS[domain], num_threads=4, grader=grader
    )
    print(result)
    assert result["passed"], result
