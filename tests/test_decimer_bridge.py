"""Offline HTTP tests for the optional Rust bridge, using real process pipes."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import unittest
from unittest import mock

_ORIGIN = "https://example.invalid"
_CONSENT = "x-zao-decimer-consent"
_HELPER = r"""
import json, sys
if sys.argv[1] == "status":
    print(json.dumps({"endpoint": "https://example.invalid"}))
    sys.exit(0)
assert sys.argv[1] == "recognize" and sys.argv[3:] == ["https://example.invalid"]
data = sys.stdin.buffer.read(int(sys.argv[2]))
if data == b"crash":
    sys.exit("private helper diagnostic")
print('{"type":"progress","stage":"queued","count":0}', flush=True)
if data == b"wait":
    sys.exit(21 if sys.stdin.buffer.read(1) == b"" else 22)
print(json.dumps({"type": "done", "size": len(data), "end": data[-3:].hex(), "crop": "x" * 90000}))
"""


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "FastAPI is optional in the static suite")
class DecimerBridgeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from fastapi import FastAPI

        from app import decimer

        self.bridge = decimer
        self.app = FastAPI()
        self.app.include_router(decimer.router)
        self.enterContext(mock.patch.dict(os.environ, {
            "ZAO_MAX_UPLOAD_BYTES": "", "ZAO_ALLOWED_HOSTS": "", "ZAO_ALLOW_REMOTE_HOST_CONTROL": "",
        }))
        self.actual_command = decimer._command
        self.command = self.enterContext(
            mock.patch.object(decimer, "_command", return_value=[sys.executable, "-c", _HELPER])
        )

    async def request(self, data=b"abc", *, headers=None, peer="127.0.0.1", disconnect=False):
        # Drive ASGI directly to exercise split input, malformed framing and
        # client disconnects that a buffered HTTP test client cannot simulate.
        fields = {"host": "127.0.0.1", "content-type": "application/octet-stream",
                  "content-length": str(len(data)), _CONSENT: _ORIGIN}
        fields.update(headers or {})
        scope = {
            "type": "http", "method": "POST" if data else "GET",
            "path": "/api/decimer/recognize" if data else "/api/decimer/status",
            "headers": [(k.encode(), v.encode()) for k, v in fields.items() if v is not None],
            "query_string": b"", "client": (peer, 4577),
        }
        pieces = [data[:1], data[1:]]
        first_output = asyncio.Event()
        chunks = []
        status = None

        async def receive():
            if disconnect == "upload" and len(pieces) == 1:
                return {"type": "http.disconnect"}
            if pieces:
                return {"type": "http.request", "body": pieces.pop(0), "more_body": bool(pieces)}
            await first_output.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            else:
                chunks.append(message["body"])
                if disconnect:
                    first_output.set()

        await asyncio.wait_for(self.app(scope, receive, send), timeout=8)
        return status, b"".join(chunks)

    def test_binary_override_must_be_absolute(self):
        with mock.patch.dict(os.environ, {"ZAO_DECIMER_BIN": "relative/helper"}):
            self.assertEqual(self.actual_command(), [])
        with mock.patch.dict(os.environ, {"ZAO_DECIMER_BIN": sys.executable}):
            self.assertEqual(self.actual_command(), [sys.executable])

    async def test_probe_uses_only_the_validated_origin_and_limits(self):
        with mock.patch.dict(os.environ, {"ZAO_MAX_UPLOAD_BYTES": "200000000"}):
            status, body = await self.request(b"")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["endpoint"], _ORIGIN)
        self.assertEqual(json.loads(body)["max_bytes"], 100 * 1024 * 1024)
        self.command.return_value = [sys.executable, "-c", "raise SystemExit('secret')"]
        _, body = await self.request(b"")
        self.assertEqual(json.loads(body)["reason"], "configuration")
        self.assertNotIn(b"secret", body)
        self.command.return_value = [sys.executable + "-nonexistent"]
        _, body = await self.request(b"")
        self.assertEqual(json.loads(body)["reason"], "missing")
        self.assertFalse(json.loads(body)["available"])
        self.assertEqual((await self.request())[0], 503)

    async def test_reject_peer_missing_consent_and_bad_framing_before_launch(self):
        for data in (b"", b"abc"):
            self.assertEqual((await self.request(data, peer="192.0.2.8"))[0], 403)
        for key, value, expected in [
            (_CONSENT, None, 403), ("content-type", "text/plain", 415),
            ("content-length", None, 411), ("content-length", "0", 400),
            ("content-length", "-3", 400), ("content-length", "104857601", 413),
            ("transfer-encoding", "chunked", 400),
        ]:
            with self.subTest(key=key, value=value):
                self.assertEqual((await self.request(headers={key: value}))[0], expected)
        with mock.patch.dict(os.environ, {"ZAO_MAX_UPLOAD_BYTES": "2"}):
            self.assertEqual((await self.request())[0], 413)
        self.command.assert_not_called()

    async def test_bind_consent_reject_truncated_or_excess_body_and_enforce_one_slot(self):
        self.assertEqual((await self.request(headers={_CONSENT: "https://other.invalid"}))[0], 403)
        for size in ("1", "4"):
            self.assertEqual((await self.request(headers={"content-length": size}))[0], 400)
        self.assertTrue(self.bridge._active.acquire(blocking=False))
        try:
            self.assertEqual((await self.request())[0], 429)
        finally:
            self.bridge._active.release()
        status, body = await self.request(b"x" * 150000 + b"\0\xff\x80")
        self.assertEqual(status, 200)
        first, last = map(json.loads, body.splitlines())
        self.assertEqual(first["type"], "progress")
        self.assertEqual((last["type"], last["size"], last["end"]), ("done", 150003, "00ff80"))
        self.assertEqual(len(last["crop"]), 90000)

    async def test_disconnect_timeout_and_crash_release_the_slot(self):
        self.assertEqual((await self.request(disconnect="upload"))[0], 499)
        with mock.patch.object(self.bridge, "_reap", wraps=self.bridge._reap) as cleanup:
            status, body = await self.request(b"wait", disconnect=True)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["type"], "progress")
            self.assertEqual(cleanup.call_args.args[0].returncode, 21, "helper did not see cancellation EOF")
        with mock.patch.object(self.bridge, "_TIMEOUT", 0.3):
            _, body = await self.request(b"wait")
            self.assertEqual(json.loads(body.splitlines()[-1])["type"], "error")
        _, body = await self.request(b"crash")
        self.assertEqual(json.loads(body)["type"], "error")
        self.assertNotIn(b"private", body)
        self.assertFalse(self.bridge._active.locked())
