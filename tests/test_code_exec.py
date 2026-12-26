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

from app.dspy_modules.code_module import strip_code_fences
from tests.eval.exec import code_exec_metric, extract_code, isolation_level, run_code_test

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


@pytest.mark.parametrize(
    "escape",
    [
        "import sys\nsys.exit(0)",
        "raise SystemExit",
        "import os\nos._exit(0)",
        "if __name__ == '__main__':\n    import unittest\n    unittest.main()",
    ],
)
def test_exiting_before_the_assertions_does_not_pass(escape: str) -> None:
    """Exit code 0 is not proof the gold assertions ran."""
    wrong = f"def factorial(n):\n    return -1\n\n{escape}"
    assert not run_code_test(wrong, "assert factorial(5) == 120")
    # ...and a solution cannot fake the completion marker by printing things.
    assert not run_code_test("print('ok')\nraise SystemExit(0)", "assert False")


def test_extract_code_takes_the_first_block_and_tolerates_prose() -> None:
    assert extract_code("def f(): pass") == "def f(): pass"
    assert extract_code("Here you go:\n```python\nx = 1\n```\nEnjoy!") == "x = 1"
    assert extract_code("```py\na = 1\n```\nUsage:\n```py\nprint(a)\n```") == "a = 1"
    assert extract_code("```python\nx = 1\n") == "x = 1\n"  # truncated: no closing fence
    example = SimpleNamespace(test="assert factorial(4) == 24")
    chatty = SimpleNamespace(code=f"Sure!\n```python\n{_FACTORIAL}\n```\nHope that helps.")
    assert code_exec_metric(example, chatty) == 1.0


def test_a_fence_inside_a_docstring_is_not_the_answer() -> None:
    code = f'''"""Example:

```python
factorial(3)
```
"""
{_FACTORIAL}'''
    assert extract_code(code) == code
    example = SimpleNamespace(test="assert factorial(4) == 24")
    assert code_exec_metric(example, SimpleNamespace(code=code)) == 1.0


@pytest.mark.parametrize("junk", ["x = " + "-" * 6000 + "1", "x" + ".f()" * 6000, "x = 1\0"])
def test_runaway_output_is_wrong_not_a_crash(junk: str) -> None:
    example = SimpleNamespace(test="assert factorial(4) == 24")
    assert code_exec_metric(example, SimpleNamespace(code=junk)) == 0.0


def test_strip_code_fences() -> None:
    assert strip_code_fences("x = 1") == "x = 1"
    assert strip_code_fences("```python\nx = 1\n```") == "x = 1"
    assert strip_code_fences("``` python\n    x = 1\n```\n") == "    x = 1"
    assert strip_code_fences("```\nx = 1") == "x = 1"  # truncated
    two = "```py\na\n```\ntext\n```py\nb\n```"
    assert strip_code_fences(two) == two  # ambiguous: left for the caller


def test_isolation_level_is_reported_and_enforced() -> None:
    level = isolation_level()
    assert level in {"namespaces", "process"}
    probe = (
        "import os, socket\n"
        "def reachable():\n"
        "    try:\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=2).close()\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
    )
    if level == "namespaces":
        # Own network namespace: no route out. Own PID namespace: the parent
        # (and its environment under /proc) is not visible.
        assert run_code_test(probe, "assert not reachable()\nassert os.getppid() <= 1")
    # Either way the parent's environment is not inherited.
    assert run_code_test("import os", "assert 'HOME' not in os.environ")
