"""Windowless desktop launcher for ZAO 分子工作台."""

import ctypes
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
PYTHONW = WORKSPACE / ".venv" / "Scripts" / "pythonw.exe"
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
    ctypes.windll.user32.MessageBoxW(0, msg, "ZAO 分子工作台 - 启动失败", 0x10)


def find_browser_exe() -> str | None:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def main() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not is_server_alive():
        with LOG_FILE.open("a", encoding="utf-8") as log_f:
            subprocess.Popen(
                [
                    str(PYTHONW),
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
                creationflags=subprocess.CREATE_NO_WINDOW,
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

    browser = find_browser_exe()
    if browser:
        subprocess.Popen(
            [browser, f"--app={URL}", "--window-size=1380,880"],
            creationflags=subprocess.DETACHED_PROCESS,
        )
    else:
        webbrowser.open(URL)


if __name__ == "__main__":
    main()
