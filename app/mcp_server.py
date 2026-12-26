"""MCP server exposing the SME experts as Model Context Protocol tools.

Uses the official `mcp` SDK (`mcp.server.fastmcp.FastMCP`) — not the third-party
`fastmcp` package. MCP is the de-facto standard for surfacing tools to agent
hosts (Claude Desktop, IDEs, etc.), so this lets any MCP client route questions
to the math / code / general experts behind the same DSPy programs the HTTP API
uses.

Run it over stdio (the usual transport for local MCP hosts), or over streamable
HTTP for remote clients:

    uv run dspy-sme-mcp                                # stdio
    uv run dspy-sme-mcp --transport streamable-http    # http://127.0.0.1:8765/mcp

Requires the ``[mcp]`` extra: ``uv sync --inexact --extra mcp``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings

from app.schemas.base import ExpertDomain
from app.schemas.request import MAX_QUESTION_LEN
from app.services.expert_service import ExpertService

logger = logging.getLogger(__name__)

mcp = FastMCP("dspy-sme-expert")

_LOOPBACK_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")

_service: ExpertService | None = None
# Hosts often send several calls at once right after connecting.
_service_lock = asyncio.Lock()

# Valid domain strings for the ``domain`` argument, surfaced in error messages.
_DOMAINS = tuple(d.value for d in ExpertDomain)


def _tool_error(exc: Exception) -> ToolError:
    # Provider messages can quote keys, endpoints and prompts: log, don't send.
    logger.error("mcp.ask_expert.failed", exc_info=exc)
    return ToolError(f"The expert failed ({type(exc).__name__}).")


async def _get_service() -> ExpertService:
    """Build the expert service once, lazily, on first tool call."""
    global _service  # noqa: PLW0603 — lazy module-level singleton
    async with _service_lock:
        if _service is None:
            from app.bootstrap import build_expert_service

            _service = await build_expert_service()
    return _service


@mcp.tool()
async def ask_expert(question: str, domain: str | None = None) -> str:
    """Answer a question with the best-matching subject-matter expert.

    Domains: ``math`` (symbolic/calculus via sympy), ``code`` (Python generation),
    ``general`` (open-ended knowledge). Omit ``domain`` to let the router classify
    the question automatically.
    """
    if domain is not None and domain not in _DOMAINS:
        return f"Unknown domain {domain!r}. Valid: {', '.join(_DOMAINS)} (or omit to auto-route)."

    if not question.strip() or len(question) > MAX_QUESTION_LEN:
        return f"The question must be 1 to {MAX_QUESTION_LEN} characters long."

    service = await _get_service()
    try:
        expert, _domain, _confidence = await service.select_expert(
            question, ExpertDomain(domain) if domain is not None else None
        )
    except LookupError:
        return "No experts are available."
    except Exception as exc:  # the router is a model call too
        raise _tool_error(exc) from None
    try:
        result = await expert.generate(question, context={})
    except Exception as exc:
        raise _tool_error(exc) from None
    return str(result.get("response", ""))


@mcp.tool()
async def list_experts() -> list[dict[str, Any]]:
    """List the registered domain experts and the model each is backed by."""
    service = await _get_service()
    return await service.list_experts()


def main(argv: list[str] | None = None) -> None:
    """Console-script entry point.

    Serves over stdio by default (what local MCP hosts launch). Pass
    ``--transport streamable-http`` to serve remote clients over HTTP at
    ``http://<host>:<port>/mcp``. The HTTP transport has no built-in auth —
    bind it to localhost or put it behind an authenticating proxy. Requests
    whose Host header is not loopback are rejected unless it is listed with
    ``--allowed-host`` (a wildcard bind alone does not open that up).
    """
    import argparse

    parser = argparse.ArgumentParser(prog="dspy-sme-mcp", description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: loopback)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP bind port")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="HOST[:PORT]",
        help="Extra Host header value to accept (repeatable), e.g. sme.example.com:* — "
        "needed when binding a non-loopback --host or serving behind a proxy.",
    )
    args = parser.parse_args(argv)

    mcp.settings.host = args.host
    mcp.settings.port = args.port
    # The SDK fixes its DNS-rebinding allow-list when the server object is built
    # (at import, for loopback). Changing the bind host afterwards does not
    # widen it, so every non-loopback request would be rejected. Keep the
    # protection on and extend the allow-list explicitly instead.
    hosts = [*_LOOPBACK_HOSTS, *args.allowed_host]
    mcp.settings.transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=[f"{scheme}://{h}" for h in hosts for scheme in ("http", "https")],
    )
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
