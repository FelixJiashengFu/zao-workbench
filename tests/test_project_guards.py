"""Regression guards for the repository's own configuration files.

These run on every platform (including the scheduled macOS arm64 job) and
need nothing beyond the standard library. They protect the two decisions that
are easy to break silently: the Apple Silicon RDKit pin and the removal of the
hardcoded CUDA device from the smoke test.
"""

from __future__ import annotations

import re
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

    def test_chemistry_job_makes_rdkit_tests_mandatory(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("chemistry-tests:", text)
        self.assertIn("ZAO_REQUIRE_CHEM: '1'", text)
        self.assertIn("python -m pip install rdkit", text)
        self.assertIn("python -m unittest tests.test_egmof_bridge", text)

    def test_scheduled_arm64_workflow_targets_macos(self):
        path = ROOT / ".github" / "workflows" / "macos-arm64.yml"
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        self.assertIn("runs-on: macos-latest", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("schedule:", text)

    def test_real_smoke_job_installs_and_runs_zao(self):
        text = (ROOT / ".github" / "workflows" / "macos-arm64.yml").read_text(encoding="utf-8")
        self.assertIn("python -m pip install torch", text)
        self.assertIn("python -m pip install -r requirements.txt", text)
        self.assertIn("python smoke_test.py --device", text)

    def test_real_smoke_requires_hf_token_and_skips_without_it(self):
        text = (ROOT / ".github" / "workflows" / "macos-arm64.yml").read_text(encoding="utf-8")
        self.assertIn("secrets.HF_TOKEN", text)
        self.assertIn("available=false", text)
        self.assertIn("HUGGING_FACE_HUB_TOKEN", text)

    def test_all_actions_use_node24_major_versions(self):
        for name in ("ci.yml", "macos-arm64.yml"):
            text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
            self.assertNotIn("actions/checkout@v4", text)
            self.assertNotIn("actions/setup-python@v5", text)
            self.assertNotIn("actions/cache@v4", text)
        arm = (ROOT / ".github" / "workflows" / "macos-arm64.yml").read_text(encoding="utf-8")
        self.assertRegex(
            arm,
            r"uses:\s+actions/cache@[0-9a-f]{40}\s+#\s*v6(?:\.\d+\.\d+)?\b",
        )

    def test_all_workflow_actions_are_pinned_to_commit_shas(self):
        pinned_re = re.compile(
            r"^\s*(?:-\s*)?uses:\s+[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\/[^\s@]+)?@[0-9a-f]{40}\s+#\s*v\d+(?:\.\d+)*\s*$"
        )
        for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
            lines = path.read_text(encoding="utf-8").splitlines()
            uses_lines = [line for line in lines if re.match(r"^\s*(?:-\s*)?uses:\s+", line)]
            self.assertTrue(uses_lines, f"expected at least one uses: directive in {path.name}")
            for line in uses_lines:
                self.assertRegex(
                    line,
                    pinned_re,
                    f"unpinned or uncommented action in {path.name}: {line!r}",
                )

    def test_dependabot_monitors_github_actions(self):
        path = ROOT / ".github" / "dependabot.yml"
        self.assertTrue(path.is_file(), "expected .github/dependabot.yml to exist")
        text = path.read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^version:\s*2\s*$")
        self.assertRegex(text, r'(?m)^\s*-\s*package-ecosystem:\s*["\']?github-actions["\']?\s*$')
        self.assertRegex(text, r'(?m)^\s*directory:\s*["\']?/["\']?\s*$')
        self.assertRegex(text, r'(?m)^\s*interval:\s*["\']?(?:daily|weekly|monthly)["\']?\s*$')


class GlassCssPerformanceGuardTests(unittest.TestCase):
    @staticmethod
    def _read_glass_css() -> str:
        return (ROOT / "app" / "static" / "glass.css").read_text(encoding="utf-8")

    def test_starfield_hidden_in_light_mode_and_static_in_dark_mode(self):
        css = self._read_glass_css()

        light_sky = re.search(
            r"(?m)^\.sky::before,\s*^\.sky::after\s*\{([^}]*)\}",
            css,
        )
        self.assertIsNotNone(light_sky, "expected default .sky::before, .sky::after rule")
        self.assertRegex(light_sky.group(1), r"\bdisplay\s*:\s*none\s*;")

        dark_sky = re.search(
            r':root\[data-theme="dark"\]\s+\.sky::before,\s*:root\[data-theme="dark"\]\s+\.sky::after\s*\{([^}]*)\}',
            css,
        )
        self.assertIsNotNone(dark_sky, "expected dark-mode starfield pseudo-element rule")
        self.assertRegex(dark_sky.group(1), r"\bdisplay\s*:\s*block\s*;")
        self.assertRegex(dark_sky.group(1), r"\binset\s*:\s*0\s*;")
        self.assertNotIn("inset: -50%", css)

        self.assertNotIn("@keyframes drift", css)
        self.assertNotRegex(css, r"\banimation\s*:[^;]*\bdrift\b")

    def test_queue_progress_animation_is_gated_behind_active_and_uses_transform(self):
        css = self._read_glass_css()

        base_after = re.search(r"(?m)^\.queue-progress::after\s*\{([^}]*)\}", css)
        self.assertIsNotNone(base_after, "expected .queue-progress::after rule")
        self.assertRegex(base_after.group(1), r"\bleft\s*:\s*0\s*;")
        self.assertNotRegex(base_after.group(1), r"\banimation\s*:")

        active_after = re.search(r"(?m)^\.queue-progress\.active::after\s*\{([^}]*)\}", css)
        self.assertIsNotNone(active_after, "expected .queue-progress.active::after rule")
        self.assertRegex(active_after.group(1), r"\banimation\s*:[^;]*\bindeterminate\b")

        keyframes = re.search(r"@keyframes\s+indeterminate\s*\{([\s\S]*?)\n\}", css)
        self.assertIsNotNone(keyframes, "expected @keyframes indeterminate block")
        body = keyframes.group(1)
        self.assertIn("translateX(-100%)", body)
        self.assertIn("translateX(295%)", body)
        self.assertNotRegex(body, r"\bleft\s*:")

    def test_reduced_motion_targets_active_queue_progress_without_sky(self):
        css = self._read_glass_css()
        reduced = re.search(
            r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)\s*\{([\s\S]*?)\n\}",
            css,
        )
        self.assertIsNotNone(reduced, "expected prefers-reduced-motion media query")
        block = reduced.group(1)
        self.assertIn(".queue-progress.active::after", block)
        self.assertNotIn(".sky::before", block)
        self.assertNotIn(".sky::after", block)
        self.assertRegex(block, r"\banimation\s*:\s*none\s*;")


if __name__ == "__main__":
    unittest.main()
