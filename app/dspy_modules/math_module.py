"""MathProgram — ``dspy.ReAct`` over ``SolveMathProblem`` with sympy tools.

Why ReAct and not CodeAct: the DSPy docs explicitly forbid CodeAct tools from
calling external libraries (sympy, numpy, etc.) — the tool bodies have to be
self-contained. ReAct has no such restriction; the model chooses which tool to
call and we own the implementation, so sympy is fair game.

A deterministic sympy fast-path runs before the ReAct loop kicks in: for
questions that are pure arithmetic expressions (digits and ``+ - * / ( ) ^``
only, e.g. ``"2 + 2"``, ``"144 / 12"``, ``"1/2 + 1/3"``), we short-circuit to a
one-shot exact evaluation. This keeps simple queries cheap and exact.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import dspy

from .math_worker import pool
from .safe_math import MAX_EXPR_LEN, exact_text, parse_expression, reject_reason
from .signatures import SolveMathProblem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tools exposed to ReAct. Each is a plain function with a typed signature and
# a clear docstring — DSPy turns those into tool-call specs for the LM.
#
# Their arguments are hostile: an unauthenticated user steers the LM that writes
# them. Nothing here evaluates them. Every tool hands its text to `_run`, which
# checks it statically and passes it to a killable worker process that parses it
# with an allowlisted interpreter (see safe_math.py and math_worker.py). DSPy
# calls tools with *keyword* arguments, so the checks cover every argument by
# construction rather than wrapping the function and inspecting ``*args``.
# ---------------------------------------------------------------------------

# High-order derivatives and series grow explosively. The worker would be killed
# at the timeout anyway; refusing up front gives the model a usable reason.
_MAX_DERIVATIVE_ORDER = 8
_MAX_SERIES_ORDER = 8


def _order_refusal(order: object, cap: int, what: str) -> str | None:
    """Refuse a tool ``order`` that is not a small positive integer."""
    if isinstance(order, bool) or not isinstance(order, int) or order < 1 or order > cap:
        return f"[refused: {what} order must be an integer from 1 to {cap}]"
    return None


def _run(op: str, **arguments: Any) -> str:
    """Run one math operation in the worker pool and render the outcome as text."""
    for value in arguments.values():
        if isinstance(value, str):
            reason = reject_reason(value)
            if reason is not None:
                return f"[refused: {reason}]"
        elif not isinstance(value, int):
            return "[refused: arguments must be text]"
    reply = pool.run(op, **arguments)
    if "ok" in reply:
        return reply["ok"]
    kind, detail = next(iter(reply.items()))
    return f"[{kind}: {detail}]"


def evaluate_expression(expression: str) -> str:
    """Evaluate a numeric or symbolic expression and return it in exact form.

    ``1/2 + 1/3`` is ``5/6`` and ``sqrt(144)`` is ``12``. This does not call
    ``.evalf()``, which would turn those into ``0.8333…`` and ``12.0`` and
    break the simplest-form contract on ``SolveMathProblem``.
    """
    return _run("evaluate", expression=expression)


def solve_equation(equation: str, variable: str = "x") -> str:
    """Solve an equation for the given variable. ``equation`` may use ``=`` or be already moved to one side."""
    return _run("solve", equation=equation, variable=variable)


def differentiate(expression: str, variable: str = "x", order: int = 1) -> str:
    """Compute the derivative of an expression with respect to ``variable`` to the given order."""
    refusal = _order_refusal(order, _MAX_DERIVATIVE_ORDER, "derivative")
    if refusal:
        return refusal
    return _run("differentiate", expression=expression, variable=variable, order=order)


def integrate(expression: str, variable: str = "x") -> str:
    """Compute the indefinite integral of an expression with respect to ``variable``."""
    return _run("integrate", expression=expression, variable=variable)


def simplify(expression: str) -> str:
    """Simplify a symbolic expression."""
    return _run("simplify", expression=expression)


def factor(expression: str) -> str:
    """Factor a polynomial expression."""
    return _run("factor", expression=expression)


def series_expansion(expression: str, variable: str = "x", point: str = "0", order: int = 5) -> str:
    """Compute the Taylor series of an expression around ``point`` to the given ``order``."""
    refusal = _order_refusal(order, _MAX_SERIES_ORDER, "series")
    if refusal:
        return refusal
    return _run("series", expression=expression, variable=variable, point=str(point), order=order)


MATH_TOOLS = [
    evaluate_expression,
    solve_equation,
    differentiate,
    integrate,
    simplify,
    factor,
    series_expansion,
]


# ---------------------------------------------------------------------------
# Fast-path: evaluate pure arithmetic without the LM.
# ---------------------------------------------------------------------------

_ARITHMETIC_ONLY = re.compile(r"^[\d\s+\-*/().^]+$")


def _eval_arithmetic(candidate: str) -> str | None:
    """Exact value of a digits-and-operators expression, or ``None``.

    Runs in-process: the text can contain no names or calls, and
    ``reject_reason`` bounds the size of every power, so the work is small by
    construction. ``1/2 + 1/3`` is ``5/6``, not ``0.8333…``.
    """
    if reject_reason(candidate) is not None:
        return None
    try:
        result = parse_expression(candidate)
        # 1/0 is sympy's ``zoo``; that deserves an explanation, not a symbol.
        return exact_text(result) if getattr(result, "is_finite", False) else None
    except Exception:  # not an expression after all ("1..2", "7 8"), or unprintable
        logger.debug("math.fast_path.skipped", exc_info=True)
        return None


def _try_fast_path(question: str) -> str | None:
    """Return an answer if the question is a clean expression solvable by sympy alone."""
    candidate = question.strip().rstrip(".?!")
    for prefix in ("what is ", "calculate ", "compute ", "evaluate "):
        if candidate.lower().startswith(prefix):
            candidate = candidate[len(prefix) :].strip()
            break
    if not candidate or len(candidate) > MAX_EXPR_LEN or not _ARITHMETIC_ONLY.match(candidate):
        return None
    return _eval_arithmetic(candidate)


class MathProgram(dspy.Module):
    """ReAct-based math solver with a deterministic sympy fast-path."""

    def __init__(self, max_iters: int = 6) -> None:
        super().__init__()
        self.react = dspy.ReAct(SolveMathProblem, tools=MATH_TOOLS, max_iters=max_iters)

    def forward(self, question: str, **_: Any) -> dspy.Prediction:
        fast = _try_fast_path(question)
        if fast is not None:
            return dspy.Prediction(
                reasoning=f"Direct evaluation of '{question.strip()}'.",
                answer=fast,
            )
        return self.react(question=question)
