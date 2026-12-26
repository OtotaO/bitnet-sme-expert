"""Execution-based grading for the code domain.

The substring ``code_metric`` saturates (it only checks that a few tokens appear),
so it can't tell a correct solution from a plausible-looking wrong one. This
runs the model's generated code against committed assertions and grades on
*behavior* — the approach HumanEval-style code eval uses.

What the isolation is, and is not. The code comes from the model under eval on
committed prompts (not adversarial user input). It runs in a separate Python
process with a wall-clock timeout, CPU / address-space / file-size rlimits, its
own process group (killed as a group on timeout), a minimal environment and a
throwaway working directory. Where the platform allows unprivileged namespaces
(``unshare``), the child also gets its own PID, network and user namespaces, so
it cannot reach the network or read its parent's ``/proc/<pid>/environ``.
Where it does not, the child is the same user as the eval process with no such
barrier: the scrubbed environment keeps secrets out of ``os.environ`` but is
not a security boundary. ``isolation_level()`` reports which applies. It is not
a sandbox for hostile code — use the Deno/Pyodide sandbox in
``app/dspy_modules/code_module.py`` for that.

It only ever runs when a caller asks for it explicitly (``run_eval.py
--code-metric exec``, ``optimize.py --domain code_exec``, or the
``RUN_CODE_EXEC=1`` pytest gate) — never as part of a default test run.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile

DEFAULT_TIMEOUT_S = 10.0
_MEM_LIMIT_BYTES = 512 * 1024 * 1024  # 512 MB address-space cap (POSIX only)
_FILE_LIMIT_BYTES = 16 * 1024 * 1024  # largest file the child may write


def _limit_resources() -> None:  # pragma: no cover - POSIX child-process hook
    """Best-effort CPU/memory caps applied in the child before exec."""
    try:
        import resource

        resource.setrlimit(
            resource.RLIMIT_CPU, (int(DEFAULT_TIMEOUT_S) + 1, int(DEFAULT_TIMEOUT_S) + 1)
        )
        resource.setrlimit(resource.RLIMIT_AS, (_MEM_LIMIT_BYTES, _MEM_LIMIT_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (_FILE_LIMIT_BYTES, _FILE_LIMIT_BYTES))
    except Exception:
        pass  # not available on this platform; the timeout still bounds runaway


_UNSHARE = ["unshare", "--user", "--pid", "--net", "--fork", "--mount-proc"]


@functools.cache
def _namespace_prefix() -> tuple[str, ...]:
    """The ``unshare`` prefix if unprivileged namespaces work here, else ``()``."""
    if os.name != "posix" or shutil.which("unshare") is None:
        return ()
    try:
        probe = subprocess.run(
            [*_UNSHARE, sys.executable, "-I", "-c", "pass"],
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(_UNSHARE) if probe.returncode == 0 else ()


def isolation_level() -> str:
    """``"namespaces"`` (own PID/net/user namespaces) or ``"process"`` (rlimits only)."""
    return "namespaces" if _namespace_prefix() else "process"


def run_code_test(code: str, test: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> bool:
    """Return True iff ``code`` + ``test`` runs to completion within ``timeout``.

    ``test`` is assertion code that exercises whatever ``code`` defines; a failing
    assertion, an exception, a non-zero exit, or a timeout all grade as False.

    A clean exit alone is not proof the assertions ran — a solution ending in
    ``sys.exit(0)`` or ``unittest.main()`` would exit 0 before reaching them — so
    the program must also print a random per-run token placed *after* the test.
    """
    token = secrets.token_hex(16)
    program = f"{code}\n\n{test}\n\nprint({token!r})\n"
    # Minimal env: keep PATH (interpreter needs it) but drop inherited secrets.
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
    posix = os.name == "posix"
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.Popen(
            [*_namespace_prefix(), sys.executable, "-I", "-c", program],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            preexec_fn=_limit_resources if posix else None,  # noqa: PLW1509 - rlimits must be set in the child
            start_new_session=posix,
        )
        try:
            stdout, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        finally:
            # Kill the whole group: a timed-out or backgrounded grandchild must
            # not outlive the grade.
            if posix:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait()
    return proc.returncode == 0 and token in stdout.decode(errors="replace")


_FENCED_BLOCK = re.compile(r"```[ \t]*[\w+#.-]*[ \t]*\n(.*?)(?:\n```|```|\Z)", re.DOTALL)


def extract_code(text: str) -> str:
    """The code to grade: the text itself if it is Python, else its first fenced block.

    Code that parses is graded whole, because a docstring may contain a fence. Later blocks are usually usage examples, so the first is the safest reading
    of "the solution" when a model adds prose or several blocks.
    """
    # The last two: a runaway reply can be nested too deeply for the parser.
    with contextlib.suppress(SyntaxError, ValueError, MemoryError, RecursionError):
        ast.parse(text)
        return text
    match = _FENCED_BLOCK.search(text)
    return match.group(1) if match else text


def code_exec_metric(example, prediction, *_, **__) -> float:
    """DSPy-compatible metric: 1.0 if the generated code passes the gold ``test``.

    Expects the gold example to carry a ``test`` field and the prediction a
    ``code`` field. Falls back to 0.0 if either is missing.
    """
    code = extract_code(str(getattr(prediction, "code", "") or ""))
    test = str(getattr(example, "test", "") or "")
    if not code.strip() or not test.strip() or "\0" in code:  # NUL cannot be passed to Python
        return 0.0
    return float(run_code_test(code, test))
