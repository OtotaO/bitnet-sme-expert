"""Unit tests for the math tools and the deterministic fast-path (no LM required).

The tools take text written by a model that an unauthenticated user steers, so
most of this file is about hostile input: it must not execute, must not hang, and
must not take the evaluator down for the next caller.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.dspy_modules import math_module
from app.dspy_modules.math_module import MathProgram, _try_fast_path
from app.dspy_modules.math_worker import WorkerPool
from app.dspy_modules.safe_math import MAX_EXPR_LEN, reject_reason, run_operation
from app.schemas.request import MAX_QUESTION_LEN, CollaborateRequest, QueryRequest


def call_tool(name: str, **kwargs: object) -> str:
    """Call a tool the way ``dspy.ReAct`` does: through its registry, by keyword.

    The previous guard inspected positional arguments only, so tests that called
    it positionally passed while every real call went through unguarded.
    """
    return str(MathProgram().react.tools[name](**kwargs))


def evaluate(expression: str) -> str:
    return call_tool("evaluate_expression", expression=expression)


@pytest.fixture
def no_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if anything reaches the worker pool: refusals must happen before it."""

    def _explode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the worker must not be reached for a refused expression")

    monkeypatch.setattr(math_module.pool, "run", _explode)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is 2 + 2?", "4"),
        ("Calculate 15 * 24", "360"),
        ("1/2 + 1/3", "5/6"),  # exact rational, not 0.8333…
        ("144 / 12", "12"),  # exact integer, not 12.000…
        ("3 + 4 * 2", "11"),
        ("2^10", "1024"),
    ],
)
def test_fast_path_is_exact(question: str, expected: str) -> None:
    assert _try_fast_path(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "What is the derivative of x^2?",  # free symbol -> ReAct, not fast-path
        "Who discovered calculus?",  # not arithmetic
        "",  # empty
    ],
)
def test_fast_path_falls_through(question: str) -> None:
    assert _try_fast_path(question) is None


def test_fast_path_refuses_oversized_input() -> None:
    # A long arithmetic string matches the regex but must not reach sympy.
    assert _try_fast_path("1+" * MAX_EXPR_LEN + "1") is None


def test_length_guard_covers_every_argument(no_worker: None) -> None:
    oversized = "9" * (MAX_EXPR_LEN + 1)
    assert evaluate(oversized).startswith("[refused")
    assert call_tool("integrate", expression="x", variable=oversized).startswith("[refused")
    assert call_tool("series_expansion", expression="x", point=oversized).startswith("[refused")


# ---------------------------------------------------------------------------
# Regression: the tools used to end in ``sympy.sympify``, which is ``eval``. The
# first payload below ran a shell command on the server.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "template",
    [
        "__import__('pathlib').Path({path!r}).touch()",
        "sin(\"__import__('pathlib').Path({path!r}).touch()\")",
        "Symbol(__import__('pathlib').Path({path!r}).touch())",
        "Function('__import__')('pathlib').Path({path!r}).touch()",
        "[open({path!r}, 'w') for x in (1,)]",
        "(lambda: open({path!r}, 'w'))()",
        "sympify(\"open({path!r}, 'w')\")",
        "S(\"open({path!r}, 'w')\")",
        "exec(\"open({path!r}, 'w')\")",
        "x.__class__.__base__.__subclasses__()",
        "f'{{open({path!r}, chr(119))}}'",
    ],
)
@pytest.mark.parametrize(
    ("tool", "argument"),
    [
        ("evaluate_expression", "expression"),
        ("solve_equation", "equation"),
        ("simplify", "expression"),
        ("series_expansion", "point"),
        ("differentiate", "variable"),
    ],
)
def test_tools_never_execute_code(tmp_path: Path, template: str, tool: str, argument: str) -> None:
    marker = tmp_path / "p"
    arguments: dict[str, object] = {argument: template.format(path=str(marker))}
    if argument in ("variable", "point"):
        arguments["expression"] = "x**2"
    result = call_tool(tool, **arguments)
    assert result.startswith(("[error", "[refused")), result
    assert not marker.exists()


def test_worker_has_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defence in depth: even a parser escape would find no provider keys."""
    environ = Path("/proc/self/environ")
    if not environ.exists():
        pytest.skip("needs /proc")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-marker")
    pool = WorkerPool(size=1)
    try:
        assert pool.run("evaluate", expression="1+1") == {"ok": "2"}
        pid = pool._idle[0]._process.pid
        assert b"sk-secret-marker" not in Path(f"/proc/{pid}/environ").read_bytes()
    finally:
        pool.close()


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("5!", "120"),
        ("0.1 + 0.2", "3/10"),
        ("Abs(3 + 4*I)", "5"),
        ("limit(sin(x)/x, x, 0)", "1"),
        ("integrate(x^2, (x, 0, 3))", "9"),
        ("det(Matrix([[1, 2], [3, 4]]))", "-2"),
        ("Mod(7^100, 100)", "1"),
        ("binomial(8, 3)", "56"),
        ("beta + 1", "beta + 1"),  # a function name used as a variable
        ("f(x) + 1", "f(x) + 1"),
        ("x > 2", "x > 2"),
        ("0.2[3]", "7/30"),  # sympy's repeating-decimal notation
    ],
)
def test_ordinary_sympy_notation_still_works(expression: str, expected: str) -> None:
    assert evaluate(expression) == expected


@pytest.mark.parametrize("expression", ["5! + 9^9^9^9", "factorial(10^8)", "x + fibonacci(10^9)"])
def test_growth_is_bounded_where_the_static_check_cannot_see(expression: str) -> None:
    """``5!`` is not Python, so the pre-check cannot parse it; evaluation re-checks."""
    assert reject_reason(expression) is None
    started = time.monotonic()
    assert evaluate(expression).startswith("[refused")
    assert time.monotonic() - started < 5.0


def test_runaway_evaluation_is_killed_and_the_pool_recovers() -> None:
    """A thread could not be stopped: four such calls used to disable the tools."""
    pool = WorkerPool(size=1)
    try:
        assert pool.run("evaluate", expression="1+1") == {"ok": "2"}
        first = pool._idle[0]
        slow = "integrate(exp(sin(x**x))*log(cos(x)**x)*sqrt(tan(x)+x**x)*erf(x**x), x)"
        reply = pool.run("evaluate", timeout=0.3, expression=slow)
        assert "exceeded" in reply["refused"]
        assert not first.alive
        assert pool.run("evaluate", expression="2+2") == {"ok": "4"}
    finally:
        pool.close()


def test_operations_report_failures_instead_of_raising() -> None:
    assert "error" in run_operation("evaluate", {"expression": "((("})
    assert "error" in run_operation("evaluate", {})
    assert "error" in run_operation("no-such-operation", {})
    assert "refused" in run_operation("evaluate", {"expression": "(" * 200 + "1" + ")" * 200}) or (
        "error" in run_operation("evaluate", {"expression": "(" * 200 + "1" + ")" * 200})
    )


# ---------------------------------------------------------------------------
# Regression: unbounded exponentiation must be refused BEFORE sympy runs.
#
# `9^9^9^9` is seven characters, so it passed the length cap, was rewritten to
# `9**9**9**9`, and wedged a worker in the shared sympy thread pool while
# allocating until the process OOMed. The timeout bounded latency, not work.
# These tests assert the refusal happens before the worker is reached.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "9^9^9^9",  # the reported payload
        "9**9**9**9",
        "2**3**4**5",
        "2^999999999",  # single huge literal exponent
        "10**10000000",
        "(1+2)^(9^9^9)",  # tower nested inside another expression
    ],
)
def test_rejects_unbounded_exponentiation(expression: str, no_worker: None) -> None:
    assert reject_reason(expression) is not None
    assert evaluate(expression).startswith("[refused")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("2^10", "1024"),  # ordinary powers still evaluate
        ("2^100", str(2**100)),
        ("(2+3)^3", "125"),
    ],
)
def test_guard_does_not_refuse_legitimate_powers(question: str, expected: str) -> None:
    assert reject_reason(question) is None
    assert _try_fast_path(question) == expected


# ---------------------------------------------------------------------------
# Regression: the first version of the guard only bounded a *literal* base
# raised to a *literal* exponent, so two adjacent classes walked straight past
# it and reproduced the original DoS in full:
#
#   ((10^5000)^5000)^5000  — nested powers; the outer base is a BinOp, not a
#                            literal, so no size bound was ever computed.
#   2^(99999*99999)        — the exponent is a BinOp, not a literal, so it was
#                            misread as "symbolic" and allowed.
#
# Measured against sympy 1.14.0 under the repo venv: `2^(99999*99999)` reached
# 3.2 GB RSS at 25 s and was still climbing, inside a thread CPython cannot
# kill. These must be refused before the worker is reached.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        "(10^5000)^5000",  # nested power, both levels individually "small"
        "((10^5000)^5000)^5000",
        "(((10^5000)^5000)^5000)^5000",
        "(2^4999)^4999",
        "2^(99999*99999)",  # computed exponent — 3.2 GB RSS before this guard
        "2^(3*100000)",
        "2^(5000+5000)",
        "(2*2)^100000",
        "10^(2^20)",
    ],
)
def test_rejects_nested_and_computed_exponents(expression: str, no_worker: None) -> None:
    assert reject_reason(expression) is not None
    assert evaluate(expression).startswith("[refused")


@pytest.mark.parametrize(
    "expression",
    [
        "9^5000",  # ~4,800 digits — instant, must stay allowed
        "(9^9)^9",  # nested but tiny
        "2^(2+4998)",  # computed exponent, within the literal bound
        "10^4999*10^4999",  # product stays under the result-size cap
    ],
)
def test_bound_does_not_over_refuse_large_but_cheap_expressions(expression: str) -> None:
    assert reject_reason(expression) is None


def test_worst_case_allowed_expression_is_cheap() -> None:
    """Whatever the bound still admits must evaluate fast, not just eventually.

    The largest thing the size cap permits inside the length cap is a chain of
    products; if this ever becomes slow the cap is wrong.
    """
    expression = "*".join(["(10^5000)"] * 24)
    assert len(expression) <= MAX_EXPR_LEN
    assert reject_reason(expression) is None
    started = time.monotonic()
    assert not evaluate(expression).startswith("[refused")
    assert time.monotonic() - started < 2.0


def test_symbolic_exponent_is_not_refused() -> None:
    # x**n stays symbolic in sympy — no integer blow-up, so it must be allowed
    # through to the ReAct tools (differentiate, integrate, ...).
    assert reject_reason("x**n") is None
    assert reject_reason("x^2 + 3*x") is None


def test_fast_path_refuses_power_tower() -> None:
    assert _try_fast_path("What is 9^9^9^9?") is None


def test_evaluate_expression_is_exact() -> None:
    """The ReAct tool must match the fast-path: no lossy ``.evalf()``."""
    assert math_module.evaluate_expression("1/2 + 1/3") == "5/6"
    assert math_module.evaluate_expression("sqrt(144)") == "12"
    assert math_module.evaluate_expression("2.0") == "2"
    assert "x" in math_module.evaluate_expression("x**2 + x")


def test_series_and_derivative_orders_are_capped(no_worker: None) -> None:
    for order in (30, 0, -1):
        for tool in ("series_expansion", "differentiate"):
            assert call_tool(tool, expression="sin(x)", order=order).startswith("[refused")
    # DSPy's schema check rejects these first; the tool does not rely on that.
    for order in (True, "30"):
        assert math_module.series_expansion("exp(x)", order=order).startswith("[refused")  # type: ignore[arg-type]


def test_legitimate_series_and_derivative_still_run() -> None:
    assert math_module.differentiate("x**3", order=2) == "6*x"
    series = math_module.series_expansion("exp(x)", order=4)
    assert "x**4/24" in series
    assert not series.startswith("[")


def test_question_length_is_capped_at_the_api_boundary() -> None:
    """An unauthenticated endpoint must not accept an unbounded question body."""
    for model in (QueryRequest, CollaborateRequest):
        with pytest.raises(ValidationError):
            model(question="x" * (MAX_QUESTION_LEN + 1))
        assert model(question="x" * MAX_QUESTION_LEN).question


@pytest.mark.parametrize("payload", ["(99999999^5000+1)^(1/2)", "((0.1^5000)^5000)^50"])
def test_costly_arithmetic_cannot_freeze_the_server(
    payload: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Digits and operators alone kept sympy busy for minutes, in the API process,
    holding the interpreter lock: no other request was served."""
    real = math_module.pool.run
    monkeypatch.setattr(math_module.pool, "run", lambda op, **kw: real(op, timeout=1.0, **kw))
    started = time.monotonic()
    assert _try_fast_path(payload) is None
    assert time.monotonic() - started < 10


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("θ + 2*λ", "θ + 2*λ"),
        ("sin(π/2)", "1"),
        ("max(1, 2) + min(3, 4)", "5"),
        ("pow(2, 10)", "1024"),
        ("prime(10001)", "104743"),
        ("binomial(10000, 2)", "49995000"),
        ("limit(1/x, x, 0, '-')", "-oo"),
        ("N(1/3, 5)", "0.33333"),
    ],
)
def test_ordinary_notation_is_understood(expression: str, expected: str) -> None:
    assert evaluate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "integrate(exp(x)/x, x)",
        "integrate(sin(x)/x, x)",
        "integrate(cos(x)/x, x)",
        "integrate(1/log(x), x)",
        "integrate(exp(x**2), x)",
        "integrate(sin(x**2), x)",
        "integrate(cos(x**2), x)",
        "integrate(sinh(x)/x, x)",
        "integrate(abs(x), x)",
        "(x >= -2) & (x <= 2)",
        "Piecewise((x, x > 0), (1, True))",
    ],
)
def test_a_tool_can_read_back_what_a_tool_printed(expression: str) -> None:
    printed = evaluate(expression)
    assert not printed.startswith("[")
    assert evaluate(printed) == printed


@pytest.mark.parametrize("expression", ["round(3.6)", "sorted(x)", "_x + 1", "f.__class__"])
def test_unsupported_names_are_errors_not_answers(expression: str) -> None:
    assert evaluate(expression).startswith("[")


@pytest.mark.parametrize(
    "expression",
    [
        "binomial(10**7, 5*10**6)",
        "binomial(-1000000, 1000000)",
        "binomial(10**7 + 0.5, 5*10**6)",
        "prime(10**12)",
    ],
)
def test_huge_integer_functions_are_refused_up_front(expression: str) -> None:
    reply = run_operation("evaluate", {"expression": expression})
    assert "refused" in reply, reply


def test_lookalike_letters_are_the_letters_they_look_like() -> None:
    """Python folds a mathematical italic x to ``x`` in the code sympy generates. The
    parser must too, or they are two variables here and a full-width ``print`` is an
    unknown function here but the real one there."""
    x, pi = "\N{MATHEMATICAL ITALIC SMALL X}", "\N{MATHEMATICAL ITALIC SMALL PI}"
    fullwidth_print = "\N{FULLWIDTH LATIN SMALL LETTER P}rint"
    assert call_tool("differentiate", expression=f"{x}**2", variable="x") == "2*x"
    assert call_tool("differentiate", expression="x**2", variable=x) == "2*x"
    assert evaluate(f"sin({pi}/2)") == "1"
    refused = evaluate(f"N(Sum((1 + n*{fullwidth_print}(7))/factorial(n), (n, 0, oo)))")
    assert "unsupported function 'print'" in refused
