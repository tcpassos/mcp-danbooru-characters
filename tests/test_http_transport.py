"""HTTP transport: refuses exposed servers without a token, and serves MCP behind it."""
from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest
import uvicorn

from mcp_danbooru import http_transport

TOKEN = "t" * 32


def test_an_exposed_server_needs_a_token():
    with pytest.raises(http_transport.HttpConfigError):
        http_transport.check_config("0.0.0.0", "")
    http_transport.check_config("127.0.0.1", "")          # loopback may run without one


def test_a_short_token_is_refused():
    with pytest.raises(http_transport.HttpConfigError):
        http_transport.check_config("127.0.0.1", "short")


def test_settings_default_to_stdio(monkeypatch):
    for name in ("DANBOORU_TRANSPORT", "DANBOORU_HTTP_HOST", "DANBOORU_HTTP_PORT",
                 "DANBOORU_HTTP_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    cfg = http_transport.load_settings()
    assert (cfg.transport, cfg.host, cfg.port, cfg.token) == ("stdio", "127.0.0.1", 8766, "")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def served():
    from mcp_danbooru.server import mcp

    port = _free_port()
    app = http_transport.build_app(mcp, host="0.0.0.0", token=TOKEN)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=5)


def test_a_request_without_the_token_is_rejected(served):
    for headers in ({}, {"Authorization": "Bearer wrong-token-wrong-token-xx"}):
        r = httpx.post(served, json={}, headers=headers)
        assert r.status_code == 401
        assert r.json() == {"error": "unauthorized"}


async def test_a_client_with_the_token_lists_the_tools(served):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async with streamablehttp_client(served, headers={"Authorization": f"Bearer {TOKEN}"}) as (
            read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
    assert {"get_character_tags", "search_characters", "suggest_tags"} <= tools
