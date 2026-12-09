"""Tests for the execution-based code grader (tests/eval/exec.py).

These run *known-safe* code, so they execute unconditionally (no LM, no network)
and prove the harness grades behavior correctly: correct code passes, wrong code
fails, and a runaway loop is killed by the timeout rather than hanging CI.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.eval.exec import code_exec_metric, run_code_test

_FACTORIAL = "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)"


def test_correct_code_passes() -> None:
    assert run_code_test(_FACTORIAL, "assert factorial(5) == 120\nassert factorial(0) == 1")


def test_wrong_code_fails() -> None:
    assert not run_code_test("def factorial(n):\n    return 0", "assert factorial(5) == 120")


def test_exception_fails() -> None:
    assert not run_code_test("def factorial(n):\n    raise ValueError('boom')", "factorial(3)")


def test_timeout_is_killed() -> None:
    # An infinite loop must be bounded by the timeout, not hang the test run.
    assert not run_code_test("def f():\n    while True:\n        pass", "f()", timeout=2.0)


def test_metric_uses_code_and_test_fields() -> None:
    example = SimpleNamespace(test="assert factorial(4) == 24")
    good = SimpleNamespace(code=_FACTORIAL)
    bad = SimpleNamespace(code="def factorial(n):\n    return n")
    assert code_exec_metric(example, good) == 1.0
    assert code_exec_metric(example, bad) == 0.0
    # Missing fields grade as 0, never raise.
    assert code_exec_metric(SimpleNamespace(), SimpleNamespace()) == 0.0


def test_metric_unwraps_markdown_fences() -> None:
    # Models often fence the code field; that must not turn a correct answer
    # into a SyntaxError.
    example = SimpleNamespace(test="assert factorial(4) == 24")
    fenced = SimpleNamespace(code=f"```python\n{_FACTORIAL}\n```")
    assert code_exec_metric(example, fenced) == 1.0


def _rows(split: str) -> list[dict]:
    path = Path(__file__).parent / "eval" / "datasets" / f"code_exec.{split}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("split", ["train", "holdout"])
def test_gold_set_is_self_consistent(split: str) -> None:
    """Every committed item's reference solution must pass its own test.

    Guards against a poisoned or mistaken gold test, which would otherwise
    silently cap the achievable score. Also rejects a vacuous test (one that
    passes with no code at all). The references are committed and reviewed, so
    executing them here is not running untrusted code.
    """
    rows = _rows(split)
    assert len(rows) >= (50 if split == "holdout" else 20)
    for row in rows:
        assert row["language"] == "python"
        assert run_code_test(row["code"], row["test"]), f"reference fails: {row['request']}"
        assert not run_code_test("", row["test"]), f"vacuous test: {row['request']}"


def test_train_and_holdout_do_not_overlap() -> None:
    train = {r["request"] for r in _rows("train")}
    holdout = {r["request"] for r in _rows("holdout")}
    assert not train & holdout
