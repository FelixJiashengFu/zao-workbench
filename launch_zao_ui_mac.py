"""Windowless desktop launcher for ZAO 分子工作台 (macOS).

Equivalent of launch_zao_ui.pyw for macOS / Linux. Starts the local FastAPI
server (if not already running) from the project's virtualenv, waits for it
to become healthy, then opens it in an app-style browser window (or the
default browser as a fallback).

Usage: double-click this file (after making it executable), or run:
    python3 launch_zao_ui_mac.py
A matching scripts/create_shortcut_mac.sh can create a double-clickable
launcher on the Desktop.
"""

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
PYTHON = WORKSPACE / ".venv" / "bin" / "python3"
LOG_FILE = WORKSPACE / "logs" / "server.log"
URL = "http://127.0.0.1:8765"
HEALTH_URL = f"{URL}/api/health"


def is_server_alive() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def show_error(msg: str) -> None:
    """Show a native macOS dialog (falls back to stderr elsewhere)."""
    if sys.platform == "darwin":
        try:
            safe_msg = msg.replace('"', '\\"')
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'display dialog "{safe_msg}" with title "ZAO 分子工作台 - 启动失败" '
                    f'buttons {{"OK"}} default button 1 with icon caution',
                ],
                check=False,
            )
            return
        except Exception:
            pass
    print(msg, file=sys.stderr)


def find_browser_app() -> str | None:
    """Return a Chromium-based browser's executable path if present, for an app-style window."""
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    return None


def main() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    python_bin = PYTHON if PYTHON.is_file() else Path(sys.executable)

    if not is_server_alive():
        with LOG_FILE.open("a", encoding="utf-8") as log_f:
            subprocess.Popen(
                [
                    str(python_bin),
                    "-m",
                    "uvicorn",
                    "app.server:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8765",
                ],
                cwd=str(WORKSPACE),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # detach, like Windows' DETACHED_PROCESS
            )

        ready = False
        for _ in range(50):
            if is_server_alive():
                ready = True
                break
            time.sleep(0.5)

        if not ready:
            show_error(f"后端服务启动超时，请查看日志：\n{LOG_FILE}")
            sys.exit(1)

    browser = find_browser_app()
    if browser:
        subprocess.Popen(
            [browser, f"--app={URL}", "--window-size=1380,880"],
            start_new_session=True,
        )
    else:
        webbrowser.open(URL)


if __name__ == "__main__":
    main()
