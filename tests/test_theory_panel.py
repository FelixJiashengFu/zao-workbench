"""Guards for the in-app「原理与公式」panel (app/static/theory.js).

Formulas are rendered as MathML built from tiny string helpers. A single wrong
child count (for example an ``<msub>`` with one child) renders as garbage in
the browser without any console error, so these tests check the generated
markup structurally. They need only the standard library; the MathML checks
additionally need ``node`` on PATH and are skipped when it is missing.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
THEORY_JS = STATIC / "theory.js"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"

MATHML_NS = "{http://www.w3.org/1998/Math/MathML}"

# Exact child counts required by MathML Core.
FIXED_ARITY = {
    "msub": 2,
    "msup": 2,
    "msubsup": 3,
    "mfrac": 2,
    "mover": 2,
    "munder": 2,
    "munderover": 3,
    "mroot": 2,
}
# Token elements must not be empty (an empty <mo/> as a base is a common slip).
TOKENS = {"mi", "mn", "mo", "mtext"}
ALLOWED = {
    "math", "mrow", "mi", "mn", "mo", "mtext", "mspace", "msub", "msup", "msubsup",
    "mfrac", "msqrt", "mroot", "mover", "munder", "munderover", "mtable", "mtr", "mtd",
}


def load_sections() -> list[dict]:
    node = shutil.which("node")
    if node is None:
        raise unittest.SkipTest("node is not installed")
    proc = subprocess.run(
        [node, "-e", f"console.log(JSON.stringify(require({json.dumps(str(THEORY_JS))}).SECTIONS))"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"theory.js failed to load in node:\n{proc.stderr}")
    return json.loads(proc.stdout)


def math_blocks(html: str) -> list[str]:
    return re.findall(r"<math\b.*?</math>", html, flags=re.S)


def local(tag: str) -> str:
    return tag[len(MATHML_NS):] if tag.startswith(MATHML_NS) else tag


class StaticWiringTests(unittest.TestCase):
    """Pure-text checks: no node required."""

    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_theory_tab_and_panel_exist_and_match(self):
        self.assertIn('id="tab-btn-theory"', self.index)
        self.assertIn('aria-controls="panel-theory"', self.index)
        self.assertIn('id="panel-theory"', self.index)
        self.assertIn('id="theory-body"', self.index)
        self.assertIn('id="theory-toc"', self.index)

    def test_theory_script_loaded_after_app_script(self):
        app = self.index.index('src="/static/app.js"')
        theory = self.index.index('src="/static/theory.js"')
        self.assertLess(app, theory, "theory.js must load after app.js so nav buttons are already wired")

    def test_existing_tabs_are_preserved(self):
        for tab in ("encode", "train", "scaffold", "egmof", "system"):
            self.assertIn(f'id="tab-btn-{tab}"', self.index)
            self.assertIn(f'id="panel-{tab}"', self.index)

    def test_app_js_still_has_generic_tab_activation(self):
        text = APP_JS.read_text(encoding="utf-8")
        self.assertIn("function activateTab(", text)
        self.assertIn('querySelectorAll(".nav-item")', text)

    def test_no_external_resources(self):
        for path in (INDEX_HTML, THEORY_JS, STATIC / "styles.css"):
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r'(?:src|href)=["\']https?://(?!huggingface\.co)', f"{path.name}: external asset")
            self.assertNotIn("@import url(http", text, f"{path.name}: remote @import")
            self.assertNotRegex(text, r"cdn\.|googleapis|jsdelivr|unpkg|katex|mathjax", f"{path.name}: CDN reference")


class TheorySectionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections = load_sections()
        cls.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_ids_are_unique_and_numbered_in_order(self):
        ids = [s["id"] for s in self.sections]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([s["no"] for s in self.sections], [str(i) for i in range(len(self.sections))])

    def test_every_section_has_text_fields(self):
        for s in self.sections:
            for key in ("id", "no", "tag", "title", "keywords", "html"):
                self.assertTrue(s.get(key), f"section {s.get('id')} missing {key}")

    def test_internal_anchors_resolve(self):
        ids = {s["id"] for s in self.sections}
        for s in self.sections:
            for target in re.findall(r'href="#th-([a-z0-9-]+)"', s["html"]):
                self.assertIn(target, ids, f"{s['id']} links to missing section {target}")

    def test_jump_buttons_point_to_real_tabs(self):
        for s in self.sections:
            for target in re.findall(r'data-jump="([^"]+)"', s["html"]):
                self.assertIn(f'id="{target}"', self.index, f"{s['id']} jumps to missing tab {target}")

    def test_kind_badges_are_known(self):
        for s in self.sections:
            for kind in re.findall(r"kind-badge kind-([a-z]+)", s["html"]):
                self.assertIn(kind, {"impl", "std", "est"}, f"{s['id']}: unknown badge {kind}")

    def test_all_three_provenance_kinds_are_used(self):
        blob = "".join(s["html"] for s in self.sections)
        for kind in ("impl", "std", "est"):
            self.assertIn(f"kind-{kind}", blob)

    def test_each_formula_section_has_a_source_bar_or_references(self):
        for s in self.sections:
            if s["id"] == "references":
                continue
            self.assertIn("src-bar", s["html"], f"{s['id']} has no source-location bar")

    def test_mathml_is_wellformed_and_structurally_valid(self):
        total = 0
        for s in self.sections:
            for block in math_blocks(s["html"]):
                total += 1
                try:
                    root = ET.fromstring(block)
                except ET.ParseError as exc:
                    self.fail(f"{s['id']}: malformed MathML ({exc}):\n{block[:240]}")
                for el in root.iter():
                    tag = local(el.tag)
                    self.assertIn(tag, ALLOWED, f"{s['id']}: unsupported element <{tag}>")
                    if tag in FIXED_ARITY:
                        self.assertEqual(
                            len(el), FIXED_ARITY[tag],
                            f"{s['id']}: <{tag}> has {len(el)} children, needs {FIXED_ARITY[tag]}:\n{block[:240]}",
                        )
                    if tag in TOKENS:
                        self.assertTrue((el.text or "").strip() or len(el), f"{s['id']}: empty <{tag}>:\n{block[:240]}")
                    if tag == "msqrt":
                        self.assertGreaterEqual(len(el), 1, f"{s['id']}: empty <msqrt>")
                    for attr in el.attrib:
                        self.assertIn(attr, {"display", "mathvariant", "width", "xmlns"}, f"{s['id']}: attribute {attr}")
                    if el.attrib.get("mathvariant") not in (None, "normal"):
                        self.fail(f"{s['id']}: mathvariant={el.attrib['mathvariant']} is not supported by MathML Core")
        self.assertGreater(total, 60, "expected a substantial number of formulas")

    def test_cited_functions_exist_in_source(self):
        """`app/x.py · func()` chips must point at functions that really exist."""
        cited = 0
        for s in self.sections:
            for rel, name in re.findall(r"(app/[a-z_]+\.py) · ([A-Za-z_][A-Za-z0-9_]*)\(\)", s["html"]):
                cited += 1
                source = (ROOT / rel).read_text(encoding="utf-8")
                self.assertRegex(source, rf"def {name}\(", f"{s['id']}: {rel} has no function {name}()")
        self.assertGreaterEqual(cited, 8)

    def test_markdown_twin_mentions_cited_functions(self):
        twin = (ROOT / "docs" / "THEORY.md").read_text(encoding="utf-8")
        app_only = {
            "get_windows_transformer", "start_train", "_pick_local_device", "unload_windows_model", "build_egmof_rs_command",
        }
        for s in self.sections:
            for _rel, name in re.findall(r"(app/[a-z_]+\.py) · ([A-Za-z_][A-Za-z0-9_]*)\(\)", s["html"]):
                if name not in app_only:
                    self.assertTrue(name in twin, f"docs/THEORY.md does not mention {name}()")

    def test_math_display_attribute_is_block_or_inline(self):
        for s in self.sections:
            for block in math_blocks(s["html"]):
                self.assertRegex(block[:60], r'display="(block|inline)"')


if __name__ == "__main__":
    unittest.main()
