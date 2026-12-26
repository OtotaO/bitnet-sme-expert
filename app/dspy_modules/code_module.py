"""CodeProgram — DSPy code expert with optional sandboxed execution.

By default the module is a plain ``dspy.ChainOfThought`` over the
:class:`GenerateCode` signature. When ``CODE_SANDBOX_ENABLED=1`` is set *and*
the request language is Python, it switches to ``dspy.ReAct`` with a
Deno+Pyodide ``PythonInterpreter`` tool, letting the model iterate
(write → run → fix) before returning. This mirrors the tool-augmented pattern
``MathProgram`` already uses with sympy.

Why opt-in:

* Pyodide doesn't run arbitrary pip packages — only sandbox-friendly Python is
  useful here.
* The interpreter requires Deno on PATH at runtime.
* Each ReAct iteration is an extra LLM call; for one-shot codegen the latency
  isn't worth it.

Env knobs:

* ``CODE_SANDBOX_ENABLED`` — ``1`` to enable, anything else (default) to keep
  the ChainOfThought path.
* ``CODE_SANDBOX_MAX_ITERS`` — ReAct loop budget; defaults to ``3``.
* ``CODE_SANDBOX_TIMEOUT_S`` — wall-clock limit per execution; defaults to ``30``.
  DSPy's interpreter has none, so ``while True`` would hold a worker forever.
"""

from __future__ import annotations

import logging
import os
import re
import threading

import dspy

from .signatures import GenerateCode

logger = logging.getLogger(__name__)


_LANG_HINTS = {
    "python": ("python", "py ", "pandas", "numpy", "fastapi", "django", "flask"),
    "javascript": ("javascript", "node", "react", "vue", "npm "),
    "typescript": ("typescript", " ts ", "tsx", "interface "),
    "rust": ("rust", "cargo", " rs "),
    "go": (" golang", " go "),
    "sql": ("sql", "select ", "postgres", "mysql", "sqlite"),
}


def _infer_language(request: str, default: str = "python") -> str:
    """Best-effort language detection from the request text."""
    lowered = f" {request.lower()} "
    for lang, hints in _LANG_HINTS.items():
        if any(hint in lowered for hint in hints):
            return lang
    return default


_FENCE_OPEN = re.compile(r"\s*```[ \t]*[\w+#.-]*[ \t]*\n")


def strip_code_fences(code: str) -> str:
    """Unwrap a single Markdown code fence around ``code``, if there is one.

    Models often wrap the ``code`` field in a fenced block even though the field
    is already code. Left in place, that breaks anything that *runs* the output
    (the execution-graded eval) and double-fences the API response.

    A missing closing fence (a truncated completion) is tolerated. Text that has
    anything after the closing fence — trailing prose, a second block — is
    returned unchanged: guessing which part is "the" code is the caller's call.
    """
    opening = _FENCE_OPEN.match(code)
    if not opening:
        return code
    body = code[opening.end() :]
    close = body.find("```")
    if close == -1:
        return body.rstrip()
    if body[close + 3 :].strip():
        return code
    return body[:close].rstrip()


def _python_exec(code: str) -> str:
    """Execute Python in a Deno+Pyodide WASM sandbox; return stdout or error.

    Use this to verify candidate code before returning it. The sandbox has no
    host filesystem, network, or environment access. Only Python stdlib plus
    Pyodide's bundled packages (numpy, pandas, etc.) are available — pip
    installs are not supported.

    Args:
        code: A complete, runnable Python snippet. Use ``print(...)`` to
            surface values you want to inspect.

    Returns:
        The combined stdout/stderr from the snippet, or an ``[execution error]``
        prefixed message if the sandbox raised.
    """
    try:
        from dspy import PythonInterpreter
    except ImportError as exc:
        return f"[execution error] PythonInterpreter unavailable: {exc}"
    timeout = _env_int("CODE_SANDBOX_TIMEOUT_S", 30)
    timed_out = threading.Event()
    try:
        with PythonInterpreter() as interp:

            def _kill() -> None:
                timed_out.set()
                process = interp.deno_process
                if process is not None:
                    process.kill()

            watchdog = threading.Timer(timeout, _kill)
            watchdog.daemon = True
            watchdog.start()
            try:
                output = interp(code)
            finally:
                watchdog.cancel()
                # Leaving the block asks Deno to stop and waits with no limit, which
                # a snippet can outlast (a pending timer is enough). It is done: kill it.
                if interp.deno_process is not None:
                    interp.deno_process.kill()
                    interp.deno_process.wait()
        return "" if output is None else str(output)
    except Exception as exc:
        if timed_out.is_set():
            return f"[execution error] timed out after {timeout}s"
        return f"[execution error] {type(exc).__name__}: {exc}"


def _sandbox_enabled() -> bool:
    return os.environ.get("CODE_SANDBOX_ENABLED", "0").lower() in {"1", "true", "yes"}


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


def _max_iters() -> int:
    return _env_int("CODE_SANDBOX_MAX_ITERS", 3)


class CodeProgram(dspy.Module):
    """Generate / explain / debug / refactor code, optionally with execution."""

    def __init__(self) -> None:
        super().__init__()
        self.cot = dspy.ChainOfThought(GenerateCode)
        if _sandbox_enabled():
            self.react = dspy.ReAct(
                GenerateCode,
                tools=[_python_exec],
                max_iters=_max_iters(),
            )
            logger.info("code_module.sandbox.enabled", extra={"max_iters": _max_iters()})
        else:
            self.react = None

    def forward(self, request: str, language: str | None = None) -> dspy.Prediction:
        lang = language or _infer_language(request)
        if self.react is not None and lang == "python":
            prediction = self.react(request=request, language=lang)
        else:
            prediction = self.cot(request=request, language=lang)
        prediction.code = strip_code_fences(str(getattr(prediction, "code", "") or ""))
        prediction.language = lang
        return prediction
