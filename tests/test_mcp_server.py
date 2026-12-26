"""MCP server tests via the SDK's in-memory transport (no subprocess, no LM).

``list_experts`` exercises the full build → register → initialize path without
any provider call, so it runs offline. ``ask_expert`` runs against the offline
mock LMs from ``conftest.py``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mcp", reason="requires the [mcp] extra")

from mcp.shared.memory import create_connected_server_and_client_session as connect

from app.mcp_server import mcp


async def test_tools_registered() -> None:
    async with connect(mcp._mcp_server) as client:
        await client.initialize()
        tools = await client.list_tools()
        names = {t.name for t in tools.tools}
        assert {"ask_expert", "list_experts"} <= names


async def test_ask_expert_schema_has_optional_domain() -> None:
    async with connect(mcp._mcp_server) as client:
        await client.initialize()
        tools = await client.list_tools()
        ask = next(t for t in tools.tools if t.name == "ask_expert")
        props = ask.inputSchema["properties"]
        assert "question" in props
        assert "domain" in props
        # `question` is required; `domain` is not.
        assert ask.inputSchema.get("required", []) == ["question"]


async def test_list_experts_tool_runs_offline() -> None:
    async with connect(mcp._mcp_server) as client:
        await client.initialize()
        result = await client.call_tool("list_experts", {})
        assert not result.isError
        text = " ".join(getattr(b, "text", "") for b in result.content)
        assert "Expert" in text  # e.g. "Math Expert"


async def test_ask_expert_routes_and_answers(mock_lms, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.mcp_server as server
    from app.bootstrap import build_expert_service

    monkeypatch.setattr(server, "_service", await build_expert_service(configure=False))
    async with connect(mcp._mcp_server) as client:
        await client.initialize()
        routed = await client.call_tool("ask_expert", {"question": "Capital of Canada?"})
        assert not routed.isError
        assert "Ottawa" in routed.content[0].text
        explicit = await client.call_tool("ask_expert", {"question": "6 * 7", "domain": "math"})
        assert explicit.content[0].text.startswith("42")
        bad = await client.call_tool("ask_expert", {"question": "hi", "domain": "poetry"})
        assert "Unknown domain" in bad.content[0].text


def test_cli_selects_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.mcp_server as server

    calls: list[str] = []
    monkeypatch.setattr(server.mcp, "run", lambda transport="stdio": calls.append(transport))
    server.main([])
    server.main(["--transport", "streamable-http", "--port", "9123"])
    assert calls == ["stdio", "streamable-http"]
    assert server.mcp.settings.port == 9123
    assert server.mcp.settings.host == "127.0.0.1"  # loopback unless asked otherwise
    security = server.mcp.settings.transport_security
    assert security.enable_dns_rebinding_protection
    assert security.allowed_hosts == ["127.0.0.1:*", "localhost:*", "[::1]:*"]

    # A wildcard bind does not silently open the Host allow-list; naming a host does.
    server.main(["--transport", "streamable-http", "--host", "0.0.0.0"])
    assert "0.0.0.0:*" not in server.mcp.settings.transport_security.allowed_hosts
    server.main(["--transport", "streamable-http", "--allowed-host", "sme.example.com:*"])
    security = server.mcp.settings.transport_security
    assert security.enable_dns_rebinding_protection
    assert "sme.example.com:*" in security.allowed_hosts
    assert "https://sme.example.com:*" in security.allowed_origins


async def test_concurrent_first_calls_build_one_service(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import app.mcp_server as server
    from app import bootstrap

    built: list[object] = []

    async def build() -> object:
        await asyncio.sleep(0.01)
        built.append(object())
        return built[-1]

    monkeypatch.setattr(bootstrap, "build_expert_service", build)
    monkeypatch.setattr(server, "_service", None)
    monkeypatch.setattr(server, "_service_lock", asyncio.Lock())
    services = await asyncio.gather(*(server._get_service() for _ in range(5)))
    assert len(built) == 1
    assert all(s is built[0] for s in services)


@pytest.mark.parametrize("error", [RuntimeError("bad key: sk-leak"), KeyError("sk-leak")])
async def test_provider_errors_do_not_reach_the_client(
    mock_lms, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    import app.mcp_server as server
    from app.bootstrap import build_expert_service

    service = await build_expert_service(configure=False)
    monkeypatch.setattr(server, "_service", service)

    async def boom(*_: object, **__: object) -> None:
        raise error

    for expert in service._experts.values():
        monkeypatch.setattr(expert, "generate", boom)
    async with connect(mcp._mcp_server) as client:
        await client.initialize()
        result = await client.call_tool("ask_expert", {"question": "hi", "domain": "math"})
    assert result.isError
    assert type(error).__name__ in result.content[0].text
    assert "sk-leak" not in result.content[0].text
