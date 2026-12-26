"""Safe symbolic math: a restricted parser, the sympy operations, and a worker loop.

Why this exists. The expressions the math tools receive are written by an LM
that is itself steered by an unauthenticated user, so they are hostile input.
``sympy.sympify`` / ``parse_expr`` must never see them: both end in Python's
``eval``, and ``__import__("os").system(...)`` is a valid "expression".

Two independent layers:

1. :func:`parse_expression` never calls ``eval``. It borrows sympy's tokenizer
   transformations (so ``x^2``, ``5!`` and ``0.1`` mean what they always did) and
   then interprets the resulting syntax tree itself, admitting only numbers,
   symbols, arithmetic, comparisons and an explicit list of functions. There is
   no attribute access, no subscripting, and no way for a string to reach sympy
   (whose functions would ``sympify`` it).
2. The operations run in a separate worker process (this file, executed as a
   script by ``math_module``). A runaway evaluation is *killed*, which a thread
   cannot be; memory is capped; and the environment carries no credentials.

The file is self-contained — stdlib and sympy only — so the worker can start
without importing the application.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import json
import math
import operator
import re
import sys
import tokenize
import unicodedata
from collections.abc import Callable
from typing import Any

if __name__ == "__main__" and len(sys.argv) > 1:
    # Started with ``-I`` (no PYTHONPATH, no cwd); the parent says where sympy is.
    sys.path.append(sys.argv[1])

import sympy
from sympy.parsing import sympy_parser

MAX_EXPR_LEN = 256
# A result longer than this is useless to the model and expensive as a prompt.
MAX_RESULT_CHARS = 8_000
WORKER_MEMORY_BYTES = 1 << 30  # 1 GiB address space (POSIX only)

# A literal exponent above this is refused outright. 9**5000 is ~4,800 digits —
# computed instantly, harmless — so this is far above any legitimate query.
MAX_LITERAL_EXPONENT = 5_000
# ...and, when both operands are literals, the result must fit in this many
# bits (~64 KiB of integer). Catches 2**500000 as well as 999999**99999.
_MAX_POW_RESULT_BITS = 1 << 19

# An exponent has to be evaluated in order to bound the power, so the exponent
# itself must be cheap. Anything whose own magnitude needs more bits than this
# is refused without being evaluated. 64 bits is far above any real query and
# keeps the evaluation of ordinary big literals (e.g. `2^999999999`) instant, so
# they still get the precise "exponent exceeds ..." message.
_MAX_EXPONENT_BITS = 64


class _Refused(Exception):
    """Raised by the magnitude analysis when an expression must not be evaluated."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


_UNARY_OPS: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_BINARY_OPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
# Operators whose result size is bounded by the sum of the operand sizes.
_SUM_SIZED_OPS = (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)


def _const_value(node: ast.AST) -> int | float | None:  # noqa: PLR0911 - one exit per node type
    """Exactly evaluate a constant-only arithmetic subtree, or return ``None``.

    Only ever called on subtrees whose magnitude has already been bounded by
    :func:`_magnitude_bits`, so the arithmetic here is cheap by construction.
    """
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return value

    if isinstance(node, ast.UnaryOp):
        unary = _UNARY_OPS.get(type(node.op))
        operand = _const_value(node.operand)
        if unary is None or operand is None:
            return None
        negated: int | float = unary(operand)
        return negated

    if isinstance(node, ast.BinOp):
        binary = _BINARY_OPS.get(type(node.op))
        left = _const_value(node.left)
        right = _const_value(node.right)
        if binary is None or left is None or right is None:
            return None
        # Refuse rather than materialise an exponent we have not sized.
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_LITERAL_EXPONENT:
            return None
        try:
            result: int | float = binary(left, right)
            return result
        except (ZeroDivisionError, OverflowError, ValueError, TypeError):
            return None

    return None


def _magnitude_bits(node: ast.AST) -> float | None:
    """Upper bound on ``log2(|value|)`` for a constant-only subtree.

    Returns ``None`` when the subtree contains a free symbol — sympy keeps those
    symbolic, so they cannot produce an integer blow-up. Raises :class:`_Refused`
    when the subtree provably yields a value too large to compute.

    This has to be recursive: bounding only a literal ``base ** literal``
    lets `(10^5000)^5000` and `2^(99999*99999)` through, and both of those burn
    GBs of RSS inside a thread that CPython cannot kill.
    """

    if isinstance(node, ast.Expression):
        return _magnitude_bits(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            return None
        magnitude = abs(node.value)
        return 0.0 if magnitude <= 1 else math.log2(magnitude)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _magnitude_bits(node.operand)

    if isinstance(node, ast.BinOp):
        return _binop_magnitude_bits(node)

    # Anything else (names, calls, comparisons) is symbolic as far as we know,
    # but still has to be walked so a refusal nested inside it fires.
    for child in ast.iter_child_nodes(node):
        _magnitude_bits(child)
    return None


def _cap(bits: float) -> float:
    if bits > _MAX_POW_RESULT_BITS:
        raise _Refused("result too large to compute")
    return bits


def _pow_magnitude_bits(node: ast.BinOp) -> float | None:
    """Bound ``base ** exponent``, refusing anything unbounded."""
    # Recurse into both sides first: a refusal deeper in the tree (e.g. the
    # inner (10^5000)^5000 of a three-level nest) still fires.
    base_bits = _magnitude_bits(node.left)
    exponent_bits = _magnitude_bits(node.right)

    # A power tower (a**b**c). Kept as an explicit case so the refusal reason
    # stays specific; the size bound below would also catch it.
    stripped = node.right
    while isinstance(stripped, ast.UnaryOp) and type(stripped.op) in _UNARY_OPS:
        stripped = stripped.operand
    if isinstance(stripped, ast.BinOp) and isinstance(stripped.op, ast.Pow):
        raise _Refused("chained exponentiation")

    if exponent_bits is None:
        return None  # symbolic exponent (x**n) — sympy keeps it symbolic
    if exponent_bits > _MAX_EXPONENT_BITS:
        raise _Refused(f"exponent exceeds {MAX_LITERAL_EXPONENT}")

    exponent = _const_value(node.right)
    if exponent is None:
        return None
    if abs(exponent) > MAX_LITERAL_EXPONENT:
        raise _Refused(f"exponent exceeds {MAX_LITERAL_EXPONENT}")
    if base_bits is None:
        return None  # symbolic base with a small literal exponent
    return _cap(base_bits * abs(exponent))


def _binop_magnitude_bits(node: ast.BinOp) -> float | None:
    if isinstance(node.op, ast.Pow):
        return _pow_magnitude_bits(node)

    left = _magnitude_bits(node.left)
    right = _magnitude_bits(node.right)
    if left is None or right is None:
        return None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        return _cap(max(left, right) + 1.0)
    if isinstance(node.op, _SUM_SIZED_OPS):
        # |a*b|, and the numerator+denominator of a/b, are both bounded by the
        # sum of the operand sizes.
        return _cap(left + right)
    return None


def _pow_is_unbounded(node: ast.AST) -> str | None:
    """Return a refusal reason if ``node`` contains unbounded exponentiation."""
    try:
        _magnitude_bits(node)
    except _Refused as refused:
        return refused.reason
    except RecursionError:
        return "expression nested too deeply"
    return None


def reject_reason(expression: str) -> str | None:
    """Return a refusal reason for an expression that must not be evaluated.

    ``None`` means "no static objection". Text that is not valid Python (such as
    ``5! + 9^9^9``) also returns ``None``: :func:`parse_expression` re-checks
    every power against the actual operand values, so nothing relies on this
    pre-check having understood the input.
    """
    if len(expression) > MAX_EXPR_LEN:
        return f"expression exceeds {MAX_EXPR_LEN} characters"
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    return _pow_is_unbounded(tree)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class UnsupportedExpression(ValueError):
    """The text is not an expression this parser accepts."""


_CONSTANTS: dict[str, Any] = {
    "pi": sympy.pi,
    "π": sympy.pi,
    "E": sympy.E,
    "I": sympy.I,
    "oo": sympy.oo,
    "zoo": sympy.zoo,
    "nan": sympy.nan,
    "GoldenRatio": sympy.GoldenRatio,
    "EulerGamma": sympy.EulerGamma,
}

# Everything callable from an expression. A sympy name missing here is an error,
# not an undefined function, so the caller learns that it was not evaluated.
_FUNCTION_NAMES = [
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "sinc",
    "asin",
    "acos",
    "atan",
    "acot",
    "asec",
    "acsc",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "coth",
    "sech",
    "csch",
    "asinh",
    "acosh",
    "atanh",
    "acoth",
    "asech",
    "acsch",
    "exp",
    "log",
    "ln",
    "sqrt",
    "cbrt",
    "root",
    "real_root",
    "Abs",
    "sign",
    "floor",
    "ceiling",
    "frac",
    "re",
    "im",
    "conjugate",
    "arg",
    "Max",
    "Min",
    "Mod",
    "factorial",
    "factorial2",
    "binomial",
    "gamma",
    "loggamma",
    "beta",
    "erf",
    "erfc",
    "zeta",
    "fibonacci",
    "lucas",
    "harmonic",
    "bernoulli",
    "catalan",
    "LambertW",
    # Special functions that integrate() and solve() return. The model feeds one
    # tool's result into the next, so what a tool prints should parse again. (Not
    # everything does: rarer results such as ``CRootOf`` and ``hyper`` are refused.)
    "Shi",
    "Chi",
    "elliptic_f",
    "elliptic_e",
    "elliptic_k",
    "Ei",
    "Si",
    "Ci",
    "li",
    "erfi",
    "expint",
    "fresnels",
    "fresnelc",
    "polylog",
    "uppergamma",
    "lowergamma",
    "digamma",
    "polygamma",
    "besselj",
    "bessely",
    "besseli",
    "besselk",
    "And",
    "Or",
    "Not",
    "N",
    "Heaviside",
    "DiracDelta",
    "Piecewise",
    "gcd",
    "lcm",
    "isprime",
    "prime",
    "factorint",
    "divisors",
    "totient",
    "mod_inverse",
    "Rational",
    "Matrix",
    "det",
    "Eq",
    "Ne",
    "Lt",
    "Le",
    "Gt",
    "Ge",
    "limit",
    "Limit",
    "diff",
    "Derivative",
    "integrate",
    "Integral",
    "summation",
    "Sum",
    "product",
    "Product",
    "simplify",
    "expand",
    "factor",
    "apart",
    "together",
    "cancel",
    "trigsimp",
    "solve",
]
_FUNCTIONS: dict[str, Callable[..., Any]] = {name: getattr(sympy, name) for name in _FUNCTION_NAMES}
_FUNCTIONS |= {"abs": sympy.Abs, "max": sympy.Max, "min": sympy.Min}

# Functions whose integer argument sets the size of an integer result.
# `binomial` and `prime` have bounds of their own (see `_check_growth`).
_MAX_PRIME_INDEX = 10**7
_GROWING = {
    "factorial", "factorial2", "gamma", "fibonacci", "lucas",
    "harmonic", "bernoulli", "catalan",
}  # fmt: skip

_COMPARISONS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Eq: sympy.Eq,
    ast.NotEq: sympy.Ne,
    ast.Lt: sympy.Lt,
    ast.LtE: sympy.Le,
    ast.Gt: sympy.Gt,
    ast.GtE: sympy.Ge,
}


def _normalize_names(tokens: list[Any], _local: Any, _global: Any) -> list[Any]:
    """Spell names the way Python will read them, so a mathematical italic x is ``x``."""
    return [
        (token[0], unicodedata.normalize("NFKC", token[1])) if token[0] == tokenize.NAME else token
        for token in tokens
    ]


# sympy's own tokenizer passes, minus ``lambda`` support. They rewrite tokens
# only; evaluation is what `parse_expression` replaces.
_TRANSFORMATIONS = (
    _normalize_names,
    sympy_parser.auto_symbol,
    sympy_parser.repeated_decimals,
    sympy_parser.auto_number,
    sympy_parser.factorial_notation,
    sympy_parser.convert_xor,
)
# Names `auto_symbol` must leave alone (everything else becomes a Symbol call).
_TOKEN_NAMES: dict[str, Any] = {**_CONSTANTS, **_FUNCTIONS}

_MAX_NAME_LEN = 32
_DIRECTION = re.compile(r"\+-?|-")
_NUMERIC_TEXT = re.compile(r"[0-9.]+(?:[eE][+-]?[0-9]{1,4})?")


def _checked_name(name: str) -> str:
    """``name`` if it is a plain identifier, Unicode letters (``θ``) included.

    sympy may later compile names into Python source (``lambdify``), where a
    full-width spelling of ``print`` is the real one. So normalize before any check, not after.
    """
    name = unicodedata.normalize("NFKC", name)
    if len(name) > _MAX_NAME_LEN or name.startswith("_") or not name.isidentifier():
        raise UnsupportedExpression(f"invalid name {name[:40]!r}")
    return name


def symbol(name: str) -> Any:
    """A sympy symbol from an untrusted name."""
    return sympy.Symbol(_checked_name(name))


def _text_argument(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    raise UnsupportedExpression("unsupported argument")


def _string_argument(node: ast.AST, pattern: re.Pattern[str]) -> str:
    text = _text_argument(node)
    if not pattern.fullmatch(text):
        raise UnsupportedExpression(f"unexpected text {text[:40]!r}")
    return text


def _integer_bits(value: Any) -> int | None:
    if getattr(value, "is_Rational", False):
        return max(int(value.p).bit_length(), int(value.q).bit_length())
    return None


def _power(base: Any, exponent: Any) -> Any:
    """``base ** exponent`` after bounding the size of an exact result."""
    if getattr(exponent, "is_number", False) and getattr(exponent, "is_real", False):
        if abs(exponent) > MAX_LITERAL_EXPONENT:
            raise _Refused(f"exponent exceeds {MAX_LITERAL_EXPONENT}")
        bits = _integer_bits(base)
        if bits is not None and bits > 1 and bits * abs(exponent) > _MAX_POW_RESULT_BITS:
            raise _Refused("result too large to compute")
    return base**exponent


_FUNCTIONS["pow"] = _TOKEN_NAMES["pow"] = _power


def _check_growth(name: str, args: list[Any]) -> None:
    """Refuse an integer function whose exact result would be enormous."""
    numeric = [a for a in args if getattr(a, "is_number", False) and a.is_real]
    if name == "binomial" and len(numeric) == len(args) == 2:
        n, k = (int(a) for a in numeric)
        if n < 0:  # C(-n, k) is C(n + k - 1, k) up to sign
            n = abs(k) - n - 1
        if min(abs(k), abs(n - k)) * max(1, n.bit_length()) > _MAX_POW_RESULT_BITS:
            raise _Refused("result too large to compute")
    if name == "prime" and any(a > _MAX_PRIME_INDEX for a in numeric):
        raise _Refused(f"prime argument exceeds {_MAX_PRIME_INDEX}")
    if name in _GROWING:
        for arg in args:
            if getattr(arg, "is_number", False) and abs(arg) > MAX_LITERAL_EXPONENT:
                raise _Refused(f"{name} argument exceeds {MAX_LITERAL_EXPONENT}")


def _call(node: ast.Call) -> Any:
    # ``f(x)`` for an unknown ``f`` arrives as ``Function('f')(x)``.
    if isinstance(node.func, ast.Call):
        inner = node.func
        if isinstance(inner.func, ast.Name) and inner.func.id == "Function" and not node.keywords:
            name = _checked_name(_text_argument(inner.args[0])) if len(inner.args) == 1 else ""
            # A known name we do not support must not come back as if it were an
            # answer: `round(3.6)` is an error, not an undefined function.
            if not name or hasattr(sympy, name) or hasattr(builtins, name):
                raise UnsupportedExpression(f"unsupported function {name!r}")
            return sympy.Function(name)(*[_interpret(arg) for arg in node.args])
        raise UnsupportedExpression("unsupported call")
    if not isinstance(node.func, ast.Name):
        raise UnsupportedExpression("unsupported call")

    name = node.func.id
    if name == "Symbol" and len(node.args) == 1 and not node.keywords:
        return symbol(_text_argument(node.args[0]))
    if name == "Integer" and len(node.args) == 1 and not node.keywords:
        value = node.args[0]
        # `repeated_decimals` passes digits as text; `auto_number` as an int.
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return sympy.Integer(int(_string_argument(value, _NUMERIC_TEXT)))
        return sympy.Integer(int(_interpret(value)))
    if name == "Float" and len(node.args) == 1 and not node.keywords:
        return sympy.Float(_string_argument(node.args[0], _NUMERIC_TEXT))
    if name == "Rational" and any(isinstance(a, ast.Constant) for a in node.args):
        parts = [int(_string_argument(arg, _NUMERIC_TEXT)) for arg in node.args]
        return sympy.Rational(*parts)

    function = _FUNCTIONS.get(name)
    if function is None:
        raise UnsupportedExpression(f"unsupported function {name!r}")
    kwargs: dict[str, Any] = {}
    for keyword in node.keywords:
        if name in ("limit", "Limit") and keyword.arg == "dir":
            kwargs["dir"] = _string_argument(keyword.value, _DIRECTION)
        else:
            raise UnsupportedExpression("keyword arguments are not supported")
    positional = list(node.args)
    if name in ("limit", "Limit") and len(positional) == 4 and not kwargs:
        kwargs["dir"] = _string_argument(positional.pop(), _DIRECTION)
    args = [_interpret(arg) for arg in positional]
    _check_growth(name, args)
    return function(*args, **kwargs)


def _interpret(node: ast.AST) -> Any:  # noqa: PLR0911 - one branch per node type
    """Evaluate an allowlisted syntax tree. Unknown nodes are errors."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):  # the default branch of a Piecewise
            return sympy.true if node.value else sympy.false
        if isinstance(node.value, int):
            return sympy.Integer(node.value)
        raise UnsupportedExpression("text is not supported in an expression")
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        return symbol(node.id)  # a function name used as a variable, e.g. `beta`
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_interpret(node.operand))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd | ast.BitOr):
        # How sympy prints the solution of an inequality: (-2 <= x) & (x <= 2).
        combine = sympy.And if isinstance(node.op, ast.BitAnd) else sympy.Or
        return combine(_interpret(node.left), _interpret(node.right))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _interpret(node.left), _interpret(node.right)
        if isinstance(node.op, ast.Pow):
            return _power(left, right)
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARISONS:
        compare = _COMPARISONS[type(node.ops[0])]
        return compare(_interpret(node.left), _interpret(node.comparators[0]))
    if isinstance(node, ast.Tuple):
        return tuple(_interpret(item) for item in node.elts)
    if isinstance(node, ast.List):
        return [_interpret(item) for item in node.elts]
    if isinstance(node, ast.Call):
        return _call(node)
    raise UnsupportedExpression(f"unsupported syntax ({type(node).__name__})")


def parse_expression(text: str) -> Any:
    """Turn untrusted text into a sympy object without ever evaluating it as Python.

    Raises :class:`_Refused` for something too large to compute, ``ValueError``
    or ``SyntaxError`` for something that is not a supported expression.
    """
    reason = reject_reason(text)
    if reason is not None:
        raise _Refused(reason)
    try:
        code = sympy_parser.stringify_expr(text.strip(), {}, _TOKEN_NAMES, _TRANSFORMATIONS)
        tree = ast.parse(code.strip(), mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        raise
    except Exception as exc:  # tokenizer errors (tokenize.TokenError, IndexError, ...)
        raise UnsupportedExpression(f"could not parse expression: {exc}") from exc
    return _interpret(tree.body)


# ---------------------------------------------------------------------------
# Operations. Arguments are untrusted text; results are text.
# ---------------------------------------------------------------------------


def exact_text(result: Any) -> str:
    """Render a sympy result exactly. Floats are recovered as rationals when possible."""
    if bool(getattr(result, "is_number", False)) and bool(getattr(result, "is_Float", False)):
        result = sympy.nsimplify(result, rational=True)
    return str(result)


def _evaluate(expression: str) -> str:
    result = parse_expression(expression)
    # N(...) asks for a decimal, so do not turn it back into a fraction.
    return str(result) if re.search(r"\bN\s*\(", expression) else exact_text(result)


def _arithmetic(expression: str) -> str:
    """Exact value of a digits-and-operators expression; an error if it has none."""
    result = parse_expression(expression)
    # 1/0 is sympy's ``zoo``; that deserves an explanation, not a symbol.
    if not getattr(result, "is_finite", False):
        raise UnsupportedExpression("no finite value")
    return exact_text(result)


def _solve(equation: str, variable: str) -> str:
    text = equation.replace("==", "=")
    if text.count("=") == 1 and not re.search(r"[<>!]=", text):
        lhs, rhs = text.split("=")
        target = parse_expression(lhs) - parse_expression(rhs)
    else:
        target = parse_expression(equation)
    return str(sympy.solve(target, symbol(variable)))


def _differentiate(expression: str, variable: str, order: int) -> str:
    return str(sympy.diff(parse_expression(expression), symbol(variable), order))


def _integrate(expression: str, variable: str) -> str:
    return str(sympy.integrate(parse_expression(expression), symbol(variable)))


def _simplify(expression: str) -> str:
    return str(sympy.simplify(parse_expression(expression)))


def _factor(expression: str) -> str:
    return str(sympy.factor(parse_expression(expression)))


def _series(expression: str, variable: str, point: str, order: int) -> str:
    series = sympy.series(
        parse_expression(expression), symbol(variable), parse_expression(point), order + 1
    )
    return str(series.removeO())


def _equivalent(left: str, right: str) -> str:
    difference = parse_expression(left) - parse_expression(right)
    return "true" if sympy.simplify(difference) == 0 else "false"


OPERATIONS: dict[str, Callable[..., str]] = {
    "arithmetic": _arithmetic,
    "evaluate": _evaluate,
    "solve": _solve,
    "differentiate": _differentiate,
    "integrate": _integrate,
    "simplify": _simplify,
    "factor": _factor,
    "series": _series,
    "equivalent": _equivalent,
}


def run_operation(name: str, arguments: dict[str, Any]) -> dict[str, str]:
    """Run one operation. Returns ``{"ok"|"refused"|"error": text}``; never raises."""
    try:
        text = OPERATIONS[name](**arguments)
    except _Refused as refused:
        return {"refused": refused.reason}
    except MemoryError:
        return {"refused": "result too large to compute"}
    except RecursionError:
        return {"refused": "expression nested too deeply"}
    except Exception as exc:  # any sympy failure is an answer, not a crash
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    if len(text) > MAX_RESULT_CHARS:
        return {"refused": f"result is {len(text)} characters long"}
    return {"ok": text}


def _serve() -> None:  # pragma: no cover - runs in the worker process
    """Answer one JSON request per stdin line until stdin closes."""
    alarm: Callable[[int], int] | None = None
    with contextlib.suppress(Exception):  # POSIX only
        import resource
        import signal

        resource.setrlimit(resource.RLIMIT_AS, (WORKER_MEMORY_BYTES, WORKER_MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        alarm = signal.alarm
    # Keep the protocol channel to ourselves: a stray print must not corrupt it.
    channel, sys.stdout = sys.stdout, sys.stderr
    channel.write("ready\n")
    channel.flush()
    for line in sys.stdin:
        request = json.loads(line)
        if alarm is not None:
            # Backstop for a parent that died mid-request and cannot kill us.
            alarm(int(request["timeout"]) + 5)
        reply = run_operation(request["op"], request["args"])
        if alarm is not None:
            alarm(0)
        channel.write(json.dumps(reply) + "\n")
        channel.flush()


if __name__ == "__main__":
    _serve()
