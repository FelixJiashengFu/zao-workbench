"""Dependency-free unit tests for smoke_test.pick_device.

These tests use a tiny stand-in for PyTorch, so the CI job does not need
torch, zao, RDKit or any model weights installed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smoke_test import pick_device  # noqa: E402


def fake_torch(*, cuda: bool = False, mps: bool = False, has_mps_backend: bool = True):
    """Build the smallest object that satisfies pick_device's expectations."""
    backends = SimpleNamespace()
    if has_mps_backend:
        backends.mps = SimpleNamespace(is_available=lambda: mps)
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=backends,
    )


class PickDeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda_when_available(self):
        self.assertEqual(pick_device(fake_torch(cuda=True, mps=True), "auto"), "cuda")

    def test_auto_uses_mps_on_apple_silicon(self):
        self.assertEqual(pick_device(fake_torch(cuda=False, mps=True), "auto"), "mps")

    def test_auto_falls_back_to_cpu(self):
        self.assertEqual(pick_device(fake_torch(cuda=False, mps=False), "auto"), "cpu")

    def test_auto_handles_old_torch_without_mps_backend(self):
        self.assertEqual(
            pick_device(fake_torch(cuda=False, has_mps_backend=False), "auto"), "cpu"
        )

    def test_explicit_cpu_always_allowed(self):
        self.assertEqual(pick_device(fake_torch(cuda=True, mps=True), "cpu"), "cpu")

    def test_explicit_cuda_allowed_when_available(self):
        self.assertEqual(pick_device(fake_torch(cuda=True), "cuda"), "cuda")

    def test_explicit_cuda_rejected_when_unavailable(self):
        with self.assertRaisesRegex(RuntimeError, "cuda"):
            pick_device(fake_torch(cuda=False, mps=True), "cuda")

    def test_explicit_mps_rejected_when_unavailable(self):
        with self.assertRaisesRegex(RuntimeError, "mps"):
            pick_device(fake_torch(cuda=False, mps=False), "mps")

    def test_explicit_mps_allowed_when_available(self):
        self.assertEqual(pick_device(fake_torch(mps=True), "mps"), "mps")

    def test_default_argument_is_auto(self):
        self.assertEqual(pick_device(fake_torch(cuda=True)), "cuda")


if __name__ == "__main__":
    unittest.main()
