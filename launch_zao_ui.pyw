"""Windowless desktop launcher for ZAO 分子工作台."""

import ctypes
import os
from pathlib import Path

from app.desktop_launch import launch

WORKSPACE = Path(__file__).resolve().parent
PYTHONW = WORKSPACE / ".venv" / "Scripts" / "pythonw.exe"


def show_error(msg: str) -> None:
    ctypes.windll.user32.MessageBoxW(0, msg, "ZAO 分子工作台 - 启动失败", 0x10)


def find_browser_exe() -> str | None:
    candidates = [
        ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
        ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
        ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
        ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
        ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
    ]
    for env_name, relative_executable in candidates:
        root = os.environ.get(env_name)
        if root:
            browser = Path(root) / relative_executable
            if browser.is_file():
                return str(browser)
    return None


if __name__ == "__main__":
    raise SystemExit(launch(WORKSPACE, PYTHONW, find_browser_exe(), show_error))
