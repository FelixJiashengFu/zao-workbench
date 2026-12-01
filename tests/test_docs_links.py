"""Dependency-free unit tests for scripts/check_docs_links.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_docs_links as checker  # noqa: E402


class ExtractLinksTests(unittest.TestCase):
    def test_finds_inline_links_with_line_numbers(self):
        text = "first line\nsee [guide](docs/guide.md) and [api](API.md#section)\n"
        self.assertEqual(
            checker.extract_links(text),
            [(2, "docs/guide.md"), (2, "API.md#section")],
        )

    def test_finds_image_links(self):
        self.assertEqual(checker.extract_links("![shot](img/a.png)\n"), [(1, "img/a.png")])

    def test_ignores_fenced_code_blocks(self):
        text = "```bash\n[fake](missing.py)\n```\n[real](README.md)\n"
        self.assertEqual(checker.extract_links(text), [(4, "README.md")])

    def test_ignores_nested_fence_with_different_marker(self):
        text = "~~~\n[fake](x.md)\n~~~\n[real](y.md)\n"
        self.assertEqual(checker.extract_links(text), [(4, "y.md")])


class NormalizeTargetTests(unittest.TestCase):
    def test_external_and_anchors_are_ignored(self):
        for raw in ("https://example.com/x", "http://x", "mailto:a@b.c", "#section", "//cdn/x", ""):
            self.assertIsNone(checker.normalize_target(raw))

    def test_strips_anchor_and_query(self):
        self.assertEqual(checker.normalize_target("README.md#install"), "README.md")
        self.assertEqual(checker.normalize_target("README.md?x=1"), "README.md")

    def test_strips_title_and_angle_brackets(self):
        self.assertEqual(checker.normalize_target('<a b.md "Title">'), "a b.md")
        self.assertEqual(checker.normalize_target('file.md "Title"'), "file.md")

    def test_directory_link_is_preserved(self):
        self.assertEqual(checker.normalize_target("docs/architecture/"), "docs/architecture/")


class TreeValidationTests(unittest.TestCase):
    def test_detects_broken_and_accepts_valid_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "README.md").write_text("[ok](docs/guide.md)\n[bad](docs/nope.md)\n", encoding="utf-8")
            (root / "docs" / "guide.md").write_text("[home](../README.md)\n", encoding="utf-8")
            broken = checker.validate_tree(root)
            self.assertEqual(len(broken), 1)
            self.assertEqual(broken[0][1], 2)
            self.assertIn("nope.md", broken[0][2])

    def test_external_links_never_count_as_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text(
                "[ext](https://example.com/404)\n[anchor](#top)\n", encoding="utf-8"
            )
            self.assertEqual(checker.validate_tree(root), [])

    def test_skips_virtual_environments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            venv = root / ".venv" / "lib"
            venv.mkdir(parents=True)
            (venv / "PKG.md").write_text("[bad](missing.md)\n", encoding="utf-8")
            self.assertEqual(checker.validate_tree(root), [])

    def test_real_repository_docs_are_consistent(self):
        # Guards the actual docs shipped with the project, not just a fixture.
        self.assertEqual(checker.validate_tree(ROOT), [])


if __name__ == "__main__":
    unittest.main()
