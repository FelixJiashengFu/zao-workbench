"""Shared startup and readiness handling for the desktop launchers."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}"
STARTUP_TIMEOUT = 40.0


def is_server_alive() -> bool:
    connection = http.client.HTTPConnection(HOST, PORT, timeout=0.6)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status != 200:
            return False
        status = json.loads(response.read(4096))
        return (
            isinstance(status, dict)
            and status.get("status") == "ok"
            and type(status.get("pid")) is int
            and status["pid"] > 0
        )
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def start_server(workspace: Path, python: Path) -> None:
    log = workspace / "logs" / "server.log"
    options = (
        {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    )
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(
                [str(python), "-m", "uvicorn", "app.server:app", "--host", HOST, "--port", str(PORT)],
                cwd=workspace,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                **options,
            )
    except OSError as exc:
        raise RuntimeError(f"无法启动后端：{exc}\nPython: {python}\n日志：{log}") from exc

    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if is_server_alive():
            return
        if (exit_code := process.poll()) is not None:
            raise RuntimeError(f"后端启动失败（退出代码 {exit_code}）。请查看日志：\n{log}")
        time.sleep(0.25)

    # Only clean up the child started by this launcher.
    try:
        process.terminate()
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
    except OSError:
        pass
    raise RuntimeError(f"后端服务启动超时，请查看日志：\n{log}")


def launch(workspace: Path, venv_python: Path, browser: str | None, show_error: Callable[[str], None]) -> int:
    if not is_server_alive():
        python = venv_python if venv_python.is_file() else Path(sys.executable)
        try:
            start_server(workspace, python)
        except RuntimeError as exc:
            show_error(str(exc))
            return 1

    if browser:
        options = (
            {"creationflags": subprocess.DETACHED_PROCESS} if os.name == "nt" else {"start_new_session": True}
        )
        try:
            subprocess.Popen([browser, f"--app={URL}", "--window-size=1380,880"], **options)
            return 0
        except OSError:
            pass

    try:
        if webbrowser.open(URL):
            return 0
    except (webbrowser.Error, OSError):
        pass
    show_error(f"后端已启动，但无法打开浏览器。请手动打开：\n{URL}")
    return 1
