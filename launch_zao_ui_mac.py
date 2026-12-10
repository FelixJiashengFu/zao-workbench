"""Windowless desktop launcher for ZAO 分子工作台 (macOS).

Equivalent of launch_zao_ui.pyw for macOS / Linux. Starts the local FastAPI
server (if not already running) from the project's virtualenv, waits for it
to become healthy, then opens it in an app-style browser window (or the
default browser as a fallback).

Usage:
    python3 launch_zao_ui_mac.py
A matching scripts/create_shortcut_mac.sh can create a double-clickable
launcher on the Desktop.
"""

import subprocess
import sys
from pathlib import Path

from app.desktop_launch import launch

WORKSPACE = Path(__file__).resolve().parent
PYTHON = WORKSPACE / ".venv" / "bin" / "python3"


def show_error(msg: str) -> None:
    """Show a native macOS dialog (falls back to stderr elsewhere)."""
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'on run argv\n'
                    'display dialog (item 1 of argv) with title "ZAO 分子工作台 - 启动失败" '
                    'buttons {"OK"} default button 1 with icon caution\n'
                    'end run',
                    msg,
                ],
                check=False,
            )
            if result.returncode == 0:
                return
        except OSError:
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


if __name__ == "__main__":
    raise SystemExit(launch(WORKSPACE, PYTHON, find_browser_app(), show_error))
