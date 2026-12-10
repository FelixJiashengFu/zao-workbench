"""Dependency-free regression guards for accessible controls and semantic HTML."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
I18N_JS = STATIC / "i18n.js"
APP_JS = STATIC / "app.js"
STYLES_CSS = STATIC / "styles.css"


class AccessibleControlGuardsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = INDEX_HTML.read_text(encoding="utf-8")
        cls.i18n = I18N_JS.read_text(encoding="utf-8")
        cls.app = APP_JS.read_text(encoding="utf-8")
        cls.styles = STYLES_CSS.read_text(encoding="utf-8")

    def test_lang_toggle_uses_sr_only_span_without_aria_label(self):
        match = re.search(
            r'<button\b[^>]*id="btn-lang-toggle"[^>]*>(.*?)</button>',
            self.index,
            flags=re.S,
        )
        self.assertIsNotNone(match, "#btn-lang-toggle not found")
        opening_tag = match.group(0).split(">", 1)[0]
        self.assertNotIn("aria-label=", opening_tag)
        self.assertIn('<span class="sr-only" data-i18n="lang.aria">', match.group(1))

        fn_match = re.search(
            r"function updateToggleButton\(\)\s*\{(.*?)\n\s*\}",
            self.i18n,
            flags=re.S,
        )
        self.assertIsNotNone(fn_match, "updateToggleButton not found in i18n.js")
        self.assertNotIn('setAttribute("aria-label"', fn_match.group(1))

    def test_toggle_groups_have_initial_aria_pressed_and_shared_helper(self):
        self.assertIn("function syncToggleGroupPressed(", self.app)
        self.assertRegex(
            self.index,
            r'id="eng-btn-windows"[^>]*aria-pressed="true"',
        )
        self.assertRegex(
            self.index,
            r'id="eng-btn-wsl2"[^>]*aria-pressed="false"',
        )
        self.assertRegex(
            self.index,
            r'id="search-mode-lib"[^>]*aria-pressed="true"',
        )
        self.assertRegex(
            self.index,
            r'id="search-mode-new"[^>]*aria-pressed="false"',
        )
        # Helper is wired in engine switcher, search mode, cluster legend, and history chips.
        calls = re.findall(r"\bsyncToggleGroupPressed\(", self.app)
        self.assertGreaterEqual(len(calls), 5)

    def test_egmof_checkboxes_have_accessible_names(self):
        self.assertRegex(
            self.index,
            r'id="egmof-select-all-mofs"[^>]*aria-label="[^"]+"[^>]*data-i18n-aria-label="egmof\.select_all_title"',
        )
        self.assertIn('t("egmof.select_mof_aria"', self.app)

    def test_search_min_score_sets_aria_valuetext(self):
        self.assertIn("function setRangeValueText(", self.app)
        self.assertRegex(
            self.index,
            r'id="search-min-score"[^>]*aria-valuetext="[^"]+"',
        )
        fn_match = re.search(
            r"function updateSearchMinScoreVal\(\)\s*\{(.*?)\n\s*\}",
            self.app,
            flags=re.S,
        )
        self.assertIsNotNone(fn_match)
        self.assertIn("setRangeValueText(", fn_match.group(1))

    def test_search_exclude_self_has_switch_role_and_label(self):
        self.assertRegex(
            self.index,
            r'<label\b[^>]*for="search-exclude-self"',
        )
        self.assertRegex(
            self.index,
            r'<input\b[^>]*id="search-exclude-self"[^>]*role="switch"',
        )

    def test_search_mode_label_not_orphan_and_linked_via_aria_labelledby(self):
        self.assertNotIn('<label data-i18n="search.mode_label">', self.index)
        self.assertIn(
            '<span id="search-mode-label" class="field-label" data-i18n="search.mode_label">',
            self.index,
        )
        self.assertIn(
            '<div class="segmented" role="group" aria-labelledby="search-mode-label">',
            self.index,
        )

    def test_train_checkboxes_wrapped_in_fieldset_with_sr_only_legend(self):
        match = re.search(
            r'<fieldset class="checkbox-row">(.*?)</fieldset>',
            self.index,
            flags=re.S,
        )
        self.assertIsNotNone(match, "<fieldset class=\"checkbox-row\"> not found")
        body = match.group(1)
        self.assertIn('<legend class="sr-only" data-i18n="train.features_legend">', body)
        for control_id in ("tr-use-zao", "tr-search-blocks", "tr-use-mordred"):
            self.assertIn(f'id="{control_id}"', body)
        self.assertIn("fieldset.checkbox-row", self.styles)


if __name__ == "__main__":
    unittest.main()
