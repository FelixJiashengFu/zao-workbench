"""Keep the workbench API reachable only from this machine's own browser tab.

The server binds to ``127.0.0.1`` but has no authentication, and several routes
start local processes (``/api/egmof/*``) or stop the server (``/api/shutdown``).
Binding to loopback alone does not stop two browser-based attacks:

* **DNS rebinding** - a web page re-points its own domain to ``127.0.0.1`` and
  then talks to the API "same-origin". The request still carries the attacker's
  ``Host`` header, so only loopback host names are accepted.
* **Cross-site request forgery** - any web page can fire a ``POST`` at
  ``http://127.0.0.1:8765`` (e.g. a ``fetch`` with an untyped ``Blob`` body is
  parsed as JSON by FastAPI). Browsers attach an ``Origin`` header to such
  requests, so state-changing methods with a foreign ``Origin`` are refused.

This is a pure ASGI middleware with stdlib imports only, so it can be unit-tested
without Starlette. Extra host names (e.g. a LAN address when deliberately serving
on ``0.0.0.0``) can be allowed with ``ZAO_ALLOWED_HOSTS=host1,host2``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

# "testserver" is the Host used by Starlette's TestClient; it is a single-label
# name that public DNS cannot serve, so it cannot be used for DNS rebinding.
DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
UNSAFE_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
ALLOWED_HOSTS_ENV = "ZAO_ALLOWED_HOSTS"
ALLOW_REMOTE_EGMOF_CONFIG_ENV = "ZAO_ALLOW_REMOTE_EGMOF_CONFIG"
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def allowed_hosts_from_env(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Loopback names plus any comma-separated extras from ``ZAO_ALLOWED_HOSTS``."""
    source = os.environ if env is None else env
    extra = {h.strip().lower().strip("[]") for h in source.get(ALLOWED_HOSTS_ENV, "").split(",") if h.strip()}
    return DEFAULT_ALLOWED_HOSTS | extra


def is_exposed_beyond_loopback(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``ZAO_ALLOWED_HOSTS`` allows any non-loopback host."""
    return bool(allowed_hosts_from_env(env) - DEFAULT_ALLOWED_HOSTS)


def is_egmof_http_config_allowed(env: Mapping[str, str] | None = None) -> bool:
    """Allow HTTP mutation of ``egmof_config.json`` on loopback, or with explicit opt-in."""
    if not is_exposed_beyond_loopback(env):
        return True
    source = os.environ if env is None else env
    return source.get(ALLOW_REMOTE_EGMOF_CONFIG_ENV, "").strip().lower() in _TRUTHY_ENV_VALUES


def host_from_header(value: str) -> str | None:
    """Extract the lower-cased host name from a ``Host`` header (port and IPv6 brackets removed)."""
    value = value.strip().lower()
    if not value:
        return None
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end > 1 else None
    if value.count(":") > 1:  # bare IPv6 literal without brackets
        return value
    return value.split(":", 1)[0] or None


def origin_host(origin: str) -> str | None:
    """Host name of an ``Origin`` header, or ``None`` for ``null`` / non-HTTP origins."""
    try:
        parsed = urlsplit(origin.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    return parsed.hostname


def check_request(method: str, headers: Mapping[str, str], allowed_hosts: Iterable[str]) -> str | None:
    """Return why a request must be rejected, or ``None`` when it is allowed.

    Args:
        method: HTTP method.
        headers: Request headers with lower-cased names.
        allowed_hosts: Lower-cased host names that may be used to reach the server.
    """
    allowed = frozenset(allowed_hosts)
    host_header = headers.get("host")
    if host_header is not None and host_from_header(host_header) not in allowed:
        return f"Host {host_header!r} 不是本机地址"
    if method.upper() in UNSAFE_METHODS:
        origin = headers.get("origin")
        if origin is not None:
            if origin_host(origin) not in allowed:
                return f"来自 {origin!r} 的跨站请求"
        elif headers.get("sec-fetch-site", "").lower() == "cross-site":
            return "跨站请求"
    return None


class LocalOnlyGuard:
    """ASGI middleware that answers 403 to non-local hosts and cross-site writes."""

    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] | None = None) -> None:
        self.app = app
        self.allowed_hosts = (
            frozenset(h.lower() for h in allowed_hosts) if allowed_hosts is not None else allowed_hosts_from_env()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        method = scope.get("method", "GET") if scope["type"] == "http" else "GET"
        reason = check_request(method, headers, self.allowed_hosts)
        if reason is None:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps(
            {"detail": f"已拒绝非本机请求：{reason}。如确需从其他主机访问，请设置环境变量 {ALLOWED_HOSTS_ENV}。"},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
