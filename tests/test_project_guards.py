"""Regression guards for the repository's own configuration files.

These run on every platform (including the scheduled macOS arm64 job) and
need nothing beyond the standard library. They protect the two decisions that
are easy to break silently: the Apple Silicon RDKit pin and the removal of the
hardcoded CUDA device from the smoke test.
"""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def requirement_lines() -> list[str]:
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


class MacArm64PinTests(unittest.TestCase):
    def test_rdkit_pin_exists_for_macos_arm64(self):
        pins = [
            line
            for line in requirement_lines()
            if line.startswith("rdkit==")
            and 'sys_platform == "darwin"' in line
            and 'platform_machine == "arm64"' in line
        ]
        self.assertEqual(len(pins), 1, "expected exactly one macOS arm64 RDKit pin")
        self.assertIn("rdkit==2026.9.1", pins[0])

    def test_rdkit_pin_is_platform_scoped(self):
        """The pin must not silently become global and break Windows / Linux."""
        for line in requirement_lines():
            if line.startswith("rdkit"):
                self.assertIn('sys_platform == "darwin"', line)

    def test_core_runtime_dependencies_are_declared(self):
        lines = requirement_lines()
        for package in ("zao>=0.1.0", "fastapi>=0.115", "uvicorn>=0.30", "python-multipart>=0.0.9", "pillow>=10.0"):
            self.assertIn(package, lines, f"missing dependency: {package}")


class SmokeTestGuardTests(unittest.TestCase):
    def test_no_hardcoded_cuda_device(self):
        text = (ROOT / "smoke_test.py").read_text(encoding="utf-8")
        self.assertNotIn('device="cuda"', text)
        self.assertNotIn("device='cuda'", text)

    def test_device_selection_helper_exists(self):
        text = (ROOT / "smoke_test.py").read_text(encoding="utf-8")
        self.assertIn("def pick_device(", text)
        self.assertIn("--device", text)


class WorkflowGuardTests(unittest.TestCase):
    def test_pr_ci_does_not_target_macos_arm64(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        matrix_rows = [line.strip() for line in text.splitlines() if line.strip().startswith("os: [")]
        self.assertEqual(matrix_rows, ["os: [ubuntu-latest, windows-latest]"])

    def test_scheduled_arm64_workflow_targets_macos(self):
        path = ROOT / ".github" / "workflows" / "macos-arm64.yml"
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        self.assertIn("runs-on: macos-latest", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("schedule:", text)


if __name__ == "__main__":
    unittest.main()
