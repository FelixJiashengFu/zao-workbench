"""Runtime-safety tests for app/egmof_bridge.py: subprocess deadlines, cancellation, config validation.

Stdlib only; child processes are the current Python interpreter, so this runs on Linux, macOS and Windows CI.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import egmof_bridge as eb  # noqa: E402


def py_cmd(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class StreamingProcessTests(unittest.TestCase):
    def test_streams_lines_and_returns_exit_code(self):
        lines: list[str] = []
        rc = eb.run_streaming_process(
            py_cmd("import sys; print('a'); print('b', file=sys.stderr); sys.exit(3)"),
            timeout_sec=30,
            on_line=lines.append,
        )
        self.assertEqual(rc, 3)
        self.assertEqual(sorted(lines), ["a", "b"])

    def test_timeout_kills_silent_hang(self):
        """The old code only enforced its timeout after stdout closed, i.e. never for a hung child."""
        import time

        t0 = time.monotonic()
        with self.assertRaises(TimeoutError):
            eb.run_streaming_process(py_cmd("import time; time.sleep(60)"), timeout_sec=1, poll_interval=0.05)
        self.assertLess(time.monotonic() - t0, 20)

    def test_cancel_event_kills_process(self):
        import threading
        import time

        event = threading.Event()
        threading.Timer(0.5, event.set).start()
        t0 = time.monotonic()
        with self.assertRaises(eb.ProcessCancelled):
            eb.run_streaming_process(
                py_cmd("import time; time.sleep(60)"), timeout_sec=60, cancel_event=event, poll_interval=0.05
            )
        self.assertLess(time.monotonic() - t0, 20)

    def test_grandchild_holding_pipe_does_not_block(self):
        import time

        code = (
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print('parent done')"
        )
        lines: list[str] = []
        t0 = time.monotonic()
        rc = eb.run_streaming_process(py_cmd(code), timeout_sec=30, on_line=lines.append)
        self.assertEqual(rc, 0)
        self.assertIn("parent done", lines)
        self.assertLess(time.monotonic() - t0, 15)

    def test_no_unbounded_stdout_loops_left(self):
        server = (ROOT / "app" / "server.py").read_text(encoding="utf-8")
        self.assertNotIn("for line in proc.stdout", server)
        for rel in ("app/server.py", "app/egmof_bridge.py"):
            self.assertNotIn("proc.wait(timeout=600)", (ROOT / rel).read_text(encoding="utf-8"), rel)


class ConfigValidationTests(unittest.TestCase):
    def test_empty_values_mean_auto_detect(self):
        self.assertEqual(eb.validate_egmof_config({k: "" for k in eb.CONFIG_KEYS}), {})

    def test_rejects_missing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "nope")
            errors = eb.validate_egmof_config(
                {"egmof_rs_bin": missing, "models_dir": missing, "egmof_repo_dir": missing, "egmof_python_bin": missing}
            )
            self.assertEqual(set(errors), set(eb.CONFIG_KEYS))

    def test_accepts_real_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            errors = eb.validate_egmof_config(
                {"egmof_python_bin": sys.executable, "models_dir": tmp, "egmof_repo_dir": tmp}
            )
            self.assertEqual(errors, {})

    def test_rejects_nul_and_non_string(self):
        errors = eb.validate_egmof_config({"models_dir": "a\x00b", "egmof_rs_bin": 42})
        self.assertIn("models_dir", errors)
        self.assertIn("egmof_rs_bin", errors)

    @unittest.skipIf(os.name == "nt", "POSIX execute bit")
    def test_rejects_non_executable_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "egmof-rs"
            plain.write_text("not a program", encoding="utf-8")
            errors = eb.validate_egmof_config({"egmof_rs_bin": str(plain)})
            self.assertIn("可执行权限", errors.get("egmof_rs_bin", ""))

    def test_no_personal_scratch_paths(self):
        for rel in ("app/egmof_bridge.py", "docs/guides/EGMOF_INTEGRATION.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(".gemini", text, rel)


if __name__ == "__main__":
    unittest.main()
