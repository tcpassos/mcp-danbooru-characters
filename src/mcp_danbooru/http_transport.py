"""Serving the MCP server over streamable HTTP, for a client on another process or machine.

stdio stays the default: a client that starts the server itself needs nothing here.
HTTP is for a shared layout, such as a pod where a chat UI (Open WebUI) reaches the
server over the network.

A server bound to anything other than loopback refuses to start without a bearer
token. The token comes from the environment only and is compared in constant time.

Environment:
  DANBOORU_TRANSPORT   stdio (default) or http
  DANBOORU_HTTP_HOST   bind address (default 127.0.0.1)
  DANBOORU_HTTP_PORT   port (default 8766)
  DANBOORU_HTTP_TOKEN  bearer token; required unless bound to loopback
"""
from __future__ import annotations

import hmac
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

#: Addresses only this machine can reach: a server bound to one may run without a token.
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

#: Shortest token accepted: about 96 bits as hex or base64, out of reach of guessing.
MIN_TOKEN_LENGTH = 24

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class HttpConfigError(ValueError):
    """An HTTP setup the server will not start with."""


@dataclass(frozen=True)
class HttpSettings:
    transport: str
    host: str
    port: int
    token: str


def load_settings() -> HttpSettings:
    return HttpSettings(
        transport=os.environ.get("DANBOORU_TRANSPORT", "stdio").strip().lower() or "stdio",
        host=os.environ.get("DANBOORU_HTTP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=int(os.environ.get("DANBOORU_HTTP_PORT", "8766")),
        token=os.environ.get("DANBOORU_HTTP_TOKEN", "").strip(),
    )


def check_config(host: str, token: str) -> None:
    """Refuse an exposed server without a credential, or with a weak one."""
    if token and len(token) < MIN_TOKEN_LENGTH:
        raise HttpConfigError(
            f"DANBOORU_HTTP_TOKEN is shorter than {MIN_TOKEN_LENGTH} characters; "
            "generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    if not token and host not in LOOPBACK_HOSTS:
        raise HttpConfigError(
            f"DANBOORU_HTTP_HOST is {host}, which other machines can reach, and "
            "DANBOORU_HTTP_TOKEN is not set. Set a token, or bind to 127.0.0.1.")


class BearerTokenMiddleware:
    """Reject every HTTP request whose `Authorization` is not `Bearer <token>`.

    Pure ASGI, so the lifespan events the MCP session manager depends on pass through.
    The response never says whether a token was sent or which part was wrong.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._authorized(scope):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"error": "unauthorized"}).encode()
        await send({"type": "http.response.start", "status": 401, "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (b"www-authenticate", b'Bearer realm="mcp-danbooru"'),
        ]})
        await send({"type": "http.response.body", "body": body})

    def _authorized(self, scope: Scope) -> bool:
        for name, value in scope.get("headers") or []:
            if name.lower() == b"authorization":
                return hmac.compare_digest(value, self._expected)
        return False


def build_app(server: Any, *, host: str, token: str) -> ASGIApp:
    """The server's streamable HTTP app at `/mcp`, behind the token when one is set."""
    check_config(host, token)
    if host not in LOOPBACK_HOSTS:
        # FastMCP's DNS-rebinding guard only admits localhost Host headers; a server
        # reached by another name (a container's host, a pod's proxy) is protected by
        # the bearer token instead.
        from mcp.server.transport_security import TransportSecuritySettings

        server.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=False)
    app: ASGIApp = server.streamable_http_app()
    if token:
        app = BearerTokenMiddleware(app, token)
    return app
