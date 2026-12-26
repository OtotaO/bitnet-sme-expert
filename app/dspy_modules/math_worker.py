"""Pool of killable worker processes that run :mod:`safe_math` operations.

CPython cannot stop a running thread, so a sympy call that never finishes used to
hold a CPU and its memory until the server restarted, and four of them disabled
the math tools for good. A process can be killed: on timeout the worker is
replaced and nothing leaks.

Workers are started on first use, stay warm (importing sympy costs about a
second), and speak one JSON line per request over stdin/stdout.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import sympy

from . import safe_math

logger = logging.getLogger(__name__)

POOL_SIZE = 4
EVAL_TIMEOUT_S = 5.0
_START_TIMEOUT_S = 60.0


class _Worker:
    """One worker process. Used by a single caller at a time."""

    def __init__(self) -> None:
        # No inherited environment: provider keys must not be reachable from the
        # process that handles hostile expressions.
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TMPDIR") if k in os.environ}
        self._process = subprocess.Popen(  # noqa: S603 - fixed argv, no user input
            [
                sys.executable,
                "-I",
                str(Path(safe_math.__file__)),
                str(Path(sympy.__file__).resolve().parent.parent),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=tempfile.gettempdir(),
            text=True,
        )
        if self._read_line(_START_TIMEOUT_S) != "ready\n":
            self.kill()
            raise RuntimeError("math worker failed to start")

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    def _read_line(self, timeout: float) -> str:
        """One line of output, or ``""`` if the worker died or had to be killed."""
        assert self._process.stdout is not None
        watchdog = threading.Timer(timeout, self._process.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            return self._process.stdout.readline()
        finally:
            watchdog.cancel()

    def request(self, op: str, args: dict[str, Any], timeout: float) -> dict[str, str] | None:
        """Send one request; ``None`` means the worker is gone (timed out or crashed)."""
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(json.dumps({"op": op, "args": args, "timeout": timeout}))
            self._process.stdin.write("\n")
            self._process.stdin.flush()
        except OSError:
            return None
        line = self._read_line(timeout)
        if not line.endswith("\n"):
            return None
        reply: dict[str, str] = json.loads(line)
        return reply

    def kill(self) -> None:
        self._process.kill()
        for stream in (self._process.stdin, self._process.stdout):
            with contextlib.suppress(OSError):
                if stream is not None:
                    stream.close()
        self._process.wait()


class WorkerPool:
    """At most ``size`` workers, created on demand and replaced when killed."""

    def __init__(self, size: int = POOL_SIZE) -> None:
        self._slots = threading.BoundedSemaphore(size)
        self._lock = threading.Lock()
        self._idle: list[_Worker] = []

    def _take(self) -> _Worker:
        with self._lock:
            while self._idle:
                worker = self._idle.pop()
                if worker.alive:
                    return worker
                worker.kill()
        return _Worker()

    def run(self, op: str, *, timeout: float = EVAL_TIMEOUT_S, **args: Any) -> dict[str, str]:
        """Run ``op``. Returns ``{"ok"|"refused"|"error": text}``; never raises."""
        if not self._slots.acquire(timeout=timeout):
            return {"refused": "evaluator busy, try again"}
        try:
            try:
                worker = self._take()
            except (OSError, RuntimeError) as exc:
                logger.exception("math_worker.start_failed")
                return {"error": f"evaluator unavailable ({type(exc).__name__})"}
            reply = worker.request(op, args, timeout)
            if reply is None:
                worker.kill()
                logger.warning("math_worker.killed", extra={"op": op, "timeout_s": timeout})
                return {"refused": f"evaluation exceeded {timeout:g}s or the memory limit"}
            with self._lock:
                self._idle.append(worker)
            return reply
        finally:
            self._slots.release()

    def close(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for worker in idle:
            worker.kill()


pool = WorkerPool()
atexit.register(pool.close)
