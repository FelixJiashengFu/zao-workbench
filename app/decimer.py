"""Optional DECIMER transport. The Rust helper owns all remote requests."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from .local_guard import is_host_control_allowed

_ROOT = Path(__file__).resolve().parents[1]
_BUILD = "cargo build --release --locked --manifest-path native/decimer/Cargo.toml"
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_MAX_BYTES = 100 * 1024 * 1024
_TIMEOUT = 15 * 60
_active = threading.Lock()


async def _require_local(request: Request) -> None:
    peer = request.client.host if request.client else None
    if not is_host_control_allowed(request.headers.get("host", ""), client_host=peer):
        raise HTTPException(403, "当前访问条件不允许调用本机 DECIMER 工具。")


router = APIRouter(prefix="/api/decimer", dependencies=[Depends(_require_local)])


def _command() -> list[str]:
    override = os.environ.get("ZAO_DECIMER_BIN", "").strip()
    name = "zao-decimer.exe" if os.name == "nt" else "zao-decimer"
    binary = Path(override) if override else _ROOT / "native/decimer/target/release" / name
    return [str(binary)] if binary.is_absolute() else []


def _limit() -> int:
    try:
        value = int(os.environ.get("ZAO_MAX_UPLOAD_BYTES", ""))
    except ValueError:
        return _MAX_BYTES
    return min(value, _MAX_BYTES) if value > 0 else _MAX_BYTES


def _probe(command: list[str]) -> tuple[str, str | None]:
    # Only report the canonical origin approved by the helper. Never echo an
    # unvalidated URL from the environment, a binary path or subprocess stderr.
    if not command:
        return "", "configuration"
    try:
        result = subprocess.run(
            [*command, "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=5, check=True, creationflags=_FLAGS,
        )
        endpoint = json.loads(result.stdout)["endpoint"]
        if isinstance(endpoint, str) and endpoint:
            return endpoint, None
    except FileNotFoundError:
        return "", "missing"
    except subprocess.CalledProcessError:
        return "", "configuration"
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
        pass
    return "", "unavailable"


@router.get("/status")
def status(response: Response) -> dict[str, str | int | bool | None]:
    response.headers["Cache-Control"] = "no-store"
    endpoint, reason = _probe(_command())
    return {
        "available": bool(endpoint), "endpoint": endpoint, "reason": reason,
        "max_bytes": _limit(), "build_command": _BUILD,
    }


def _length(request: Request) -> int:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise HTTPException(415, "请以 application/octet-stream 上传单个文件。")
    lengths = request.headers.getlist("content-length")
    if not lengths:
        raise HTTPException(411, "上传文件需要 Content-Length。")
    value = lengths[0]
    if len(lengths) != 1 or "transfer-encoding" in request.headers or not value.isascii() or not value.isdecimal():
        raise HTTPException(400, "上传文件长度无效。")
    size = int(value) if len(value) <= 10 else _MAX_BYTES + 1
    if size > _limit():
        raise HTTPException(413, "文件超过 DECIMER 上传大小限制。")
    if not size:
        raise HTTPException(400, "上传文件不能为空。")
    return size


async def _upload(request: Request, proc: subprocess.Popen, size: int) -> None:
    # Do not complete the helper's length-prefixed input until the HTTP
    # framing checks out. Keep stdin open afterwards: EOF requests cancellation.
    total = 0
    final = b""
    async for chunk in request.stream():
        if not chunk:
            continue
        total += len(chunk)
        if total > size:
            raise HTTPException(400, "文件长度与 Content-Length 不符。")
        if total == size:
            final = chunk
        else:
            await asyncio.to_thread(proc.stdin.write, chunk)
    if total != size:
        raise HTTPException(400, "文件长度与 Content-Length 不符。")
    await asyncio.to_thread(proc.stdin.write, final)
    await asyncio.to_thread(proc.stdin.flush)


def _reap(proc: subprocess.Popen, *, uploaded: bool) -> None:
    # An interrupted pipe write might still own stdin's buffer lock.
    if not uploaded:
        proc.kill()
    try:
        proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    finally:
        proc.stdout.close()


async def _release(proc: subprocess.Popen | None, *, uploaded: bool) -> None:
    try:
        if proc is not None:
            with anyio.CancelScope(shield=True):
                await asyncio.to_thread(_reap, proc, uploaded=uploaded)
    finally:
        _active.release()


class _Recognition(StreamingResponse):
    """Own the child until streaming finishes, even if ASGI send is cancelled."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        super().__init__(
            self._events(), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def _events(self) -> AsyncIterator[bytes]:
        # Windows selector event loops may not support asyncio subprocesses.
        # read1 forwards small progress records immediately and also handles
        # the final large line containing the PNG crops without a line buffer.
        deadline = asyncio.get_running_loop().time() + _TIMEOUT
        try:
            while True:
                async with asyncio.timeout_at(deadline):
                    chunk = await asyncio.to_thread(self.proc.stdout.read1, 65536)
                    if not chunk:
                        if await asyncio.to_thread(self.proc.wait) == 0:
                            return
                        break
                yield chunk
        except TimeoutError:
            yield b'{"type":"error","message":"DECIMER timed out."}\n'
            return
        except OSError:
            pass
        yield b'{"type":"error","message":"DECIMER helper stopped unexpectedly."}\n'

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _release(self.proc, uploaded=True)


@router.post("/recognize")
async def recognize(request: Request) -> StreamingResponse:
    size = _length(request)
    consent = request.headers.getlist("x-zao-decimer-consent")
    if len(consent) != 1 or not consent[0]:
        raise HTTPException(403, "请先确认 DECIMER 上传地址。")
    if not _active.acquire(blocking=False):
        raise HTTPException(429, "已有 DECIMER 任务正在运行，请稍后重试。")
    proc = None
    try:
        command = _command()
        endpoint, _ = await asyncio.to_thread(_probe, command)
        if not endpoint:
            raise HTTPException(503, "DECIMER 工具不可用，请检查安装与服务地址配置。")
        if consent[0] != endpoint:
            raise HTTPException(403, "DECIMER 上传地址已变化，请重新确认。")
        proc = await anyio.to_thread.run_sync(
            lambda: subprocess.Popen(
                [*command, "recognize", str(size), endpoint], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_FLAGS,
            )
        )
        async with asyncio.timeout(60):
            await _upload(request, proc, size)
        return _Recognition(proc)
    except BaseException as exc:
        # Once returned, the response owns the process and the admission slot.
        await _release(proc, uploaded=False)
        if isinstance(exc, ClientDisconnect):
            raise HTTPException(499, "客户端已中断上传。") from exc
        if isinstance(exc, TimeoutError):
            raise HTTPException(408, "DECIMER 文件上传超时。") from exc
        if isinstance(exc, OSError):
            raise HTTPException(502, "无法向 DECIMER 工具传送文件。") from exc
        raise
