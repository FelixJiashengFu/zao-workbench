"""Unit tests for app/local_guard.py (stdlib only, no Starlette needed)."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import local_guard as lg  # noqa: E402

ALLOWED = lg.DEFAULT_ALLOWED_HOSTS


class HeaderParsingTests(unittest.TestCase):
    def test_host_from_header(self):
        self.assertEqual(lg.host_from_header("127.0.0.1:8765"), "127.0.0.1")
        self.assertEqual(lg.host_from_header("LocalHost"), "localhost")
        self.assertEqual(lg.host_from_header("[::1]:8765"), "::1")
        self.assertEqual(lg.host_from_header("evil.example:80"), "evil.example")
        self.assertIsNone(lg.host_from_header(""))
        self.assertIsNone(lg.host_from_header("[]"))

    def test_origin_host(self):
        self.assertEqual(lg.origin_host("http://127.0.0.1:8765"), "127.0.0.1")
        self.assertEqual(lg.origin_host("http://[::1]:8765"), "::1")
        self.assertEqual(lg.origin_host("https://evil.example"), "evil.example")
        self.assertIsNone(lg.origin_host("null"))
        self.assertIsNone(lg.origin_host("file:///tmp/x.html"))

    def test_env_extra_hosts(self):
        hosts = lg.allowed_hosts_from_env({"ZAO_ALLOWED_HOSTS": " 192.168.1.20 , MyBox.local,[fe80::1] "})
        self.assertIn("192.168.1.20", hosts)
        self.assertIn("mybox.local", hosts)
        self.assertIn("fe80::1", hosts)
        self.assertIn("127.0.0.1", hosts)
        self.assertEqual(lg.allowed_hosts_from_env({}), lg.DEFAULT_ALLOWED_HOSTS)


class CheckRequestTests(unittest.TestCase):
    def test_local_requests_pass(self):
        self.assertIsNone(lg.check_request("GET", {"host": "127.0.0.1:8765"}, ALLOWED))
        self.assertIsNone(
            lg.check_request("POST", {"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765"}, ALLOWED)
        )
        self.assertIsNone(lg.check_request("POST", {"host": "localhost:8765", "origin": "http://localhost:8765"}, ALLOWED))
        # curl / scripts send no Origin
        self.assertIsNone(lg.check_request("POST", {"host": "127.0.0.1:8765"}, ALLOWED))
        # Starlette TestClient
        self.assertIsNone(lg.check_request("POST", {"host": "testserver"}, ALLOWED))

    def test_dns_rebinding_host_is_rejected(self):
        self.assertIsNotNone(lg.check_request("GET", {"host": "rebind.evil.example:8765"}, ALLOWED))

    def test_cross_site_write_is_rejected(self):
        headers = {"host": "127.0.0.1:8765", "origin": "https://evil.example"}
        self.assertIsNotNone(lg.check_request("POST", headers, ALLOWED))
        self.assertIsNotNone(lg.check_request("DELETE", headers, ALLOWED))
        self.assertIsNotNone(lg.check_request("POST", {"host": "127.0.0.1:8765", "origin": "null"}, ALLOWED))
        self.assertIsNotNone(lg.check_request("POST", {"host": "127.0.0.1:8765", "sec-fetch-site": "cross-site"}, ALLOWED))

    def test_cross_site_read_is_allowed_by_guard(self):
        # Reads are protected by the browser's same-origin policy; only the Host is checked.
        self.assertIsNone(lg.check_request("GET", {"host": "127.0.0.1:8765", "origin": "https://evil.example"}, ALLOWED))


async def _ok_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _run(guard, scope):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(guard(scope, receive, send))
    return sent


def _scope(method: str, headers: dict[str, str], kind: str = "http") -> dict:
    return {
        "type": kind,
        "method": method,
        "path": "/api/shutdown",
        "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()],
    }


class MiddlewareTests(unittest.TestCase):
    def test_passes_local_request(self):
        sent = _run(lg.LocalOnlyGuard(_ok_app, ALLOWED), _scope("POST", {"Host": "127.0.0.1:8765"}))
        self.assertEqual(sent[0]["status"], 200)

    def test_blocks_cross_site_post_with_json_403(self):
        sent = _run(
            lg.LocalOnlyGuard(_ok_app, ALLOWED),
            _scope("POST", {"Host": "127.0.0.1:8765", "Origin": "https://evil.example"}),
        )
        self.assertEqual(sent[0]["status"], 403)
        detail = json.loads(sent[1]["body"].decode("utf-8"))["detail"]
        self.assertIn("ZAO_ALLOWED_HOSTS", detail)

    def test_blocks_foreign_websocket(self):
        sent = _run(lg.LocalOnlyGuard(_ok_app, ALLOWED), _scope("GET", {"Host": "evil.example"}, kind="websocket"))
        self.assertEqual(sent, [{"type": "websocket.close", "code": 1008}])

    def test_lifespan_passes_through(self):
        seen: list[str] = []

        async def app(scope, receive, send):
            seen.append(scope["type"])

        _run(lg.LocalOnlyGuard(app, ALLOWED), {"type": "lifespan"})
        self.assertEqual(seen, ["lifespan"])


class ServerWiringTests(unittest.TestCase):
    def test_server_installs_guard(self):
        text = (ROOT / "app" / "server.py").read_text(encoding="utf-8")
        self.assertIn("app.add_middleware(LocalOnlyGuard)", text)

    def test_launchers_still_bind_loopback(self):
        for name in ("launch_zao_ui_mac.py", "launch_zao_ui.pyw"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("127.0.0.1", text, name)
            self.assertNotIn("0.0.0.0", text, name)


if __name__ == "__main__":
    unittest.main()
