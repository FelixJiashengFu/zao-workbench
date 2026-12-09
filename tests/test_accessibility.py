"""Dependency-free accessibility guards for SVG labels, charts, and data tables."""

from __future__ import annotations

import ast
import html
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = ROOT / "app" / "server.py"
STATIC = ROOT / "app" / "static"
INDEX_HTML = STATIC / "index.html"
APP_JS = STATIC / "app.js"
STYLES_CSS = STATIC / "styles.css"
GLASS_CSS = STATIC / "glass.css"
THEORY_JS = STATIC / "theory.js"
THEORY_EN_JS = STATIC / "theory_en.js"


def _load_annotate_svg_label():
    """Load annotate_svg_label from app/server.py without importing torch/rdkit."""
    source = SERVER_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SERVER_PY))
    wanted_names = {"_SVG_OPEN_RE", "_SVG_LEADING_TITLE_RE", "annotate_svg_label"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted_names:
                    selected.append(node)
                    break
    mod = ast.Module(body=selected, type_ignores=[])
    ns: dict[str, object] = {"re": re, "html": html}
    exec(compile(mod, str(SERVER_PY), "exec"), ns)
    return ns["annotate_svg_label"]


def _node_eval(js_expr: str):
    node = shutil.which("node")
    if node is None:
        raise unittest.SkipTest("node is not installed")
    proc = subprocess.run(
        [node, "-e", js_expr],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"node evaluation failed:\n{proc.stderr}")
    return json.loads(proc.stdout)


class BackendSvgLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.annotate = staticmethod(_load_annotate_svg_label())
        cls.server_src = SERVER_PY.read_text(encoding="utf-8")

    def test_injects_role_aria_label_and_title_with_xml_prolog(self):
        raw = (
            "<?xml version='1.0' encoding='iso-8859-1'?>\n"
            "<svg version='1.1' baseProfile='full'\n"
            "     xmlns='http://www.w3.org/2000/svg' width='190px' height='125px'>\n"
            "<path d='M0,0 L10,10'/></svg>"
        )
        out = self.annotate(raw, 'Aspirin <"A&B">')
        self.assertIn('role="img"', out)
        self.assertIn('aria-label="Aspirin &lt;&quot;A&amp;B&quot;&gt;"', out)
        self.assertIn("<title>Aspirin &lt;&quot;A&amp;B&quot;&gt;</title>", out)
        self.assertTrue(out.startswith("<?xml"))

    def test_leaves_svg_unchanged_when_label_missing(self):
        raw = "<svg width='100' height='100'><rect/></svg>"
        self.assertEqual(self.annotate(raw, None), raw)
        self.assertEqual(self.annotate(raw, "   "), raw)

    def test_replaces_existing_label_and_title_without_duplicates(self):
        raw = '<svg width="100" role="presentation" aria-label="old"><title>old</title><g/></svg>'
        out = self.annotate(raw, "Caffeine")
        self.assertEqual(out.count('role="img"'), 1)
        self.assertEqual(out.count("aria-label="), 1)
        self.assertEqual(out.count("<title>"), 1)
        self.assertIn('aria-label="Caffeine"', out)
        self.assertIn("<title>Caffeine</title>", out)

    def test_mol_to_svg_signature_and_all_callers_pass_label(self):
        self.assertRegex(
            self.server_src,
            r"def mol_to_svg\([^)]*label\s*:\s*str\s*\|\s*None\s*=\s*None",
        )
        calls = re.findall(r"mol_to_svg\(([^)]*)\)", self.server_src)
        # 1 definition + 4 callers
        caller_args = [c for c in calls if "mol:" not in c]
        self.assertEqual(len(caller_args), 4, f"Expected 4 mol_to_svg callers, found {len(caller_args)}")
        for arg_str in caller_args:
            self.assertIn("label=", arg_str, f"mol_to_svg caller missing label=: {arg_str}")


class TableSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")

    def test_all_seven_index_tables_have_caption_and_scope_col(self):
        tables = re.findall(r"<table\b[^>]*>.*?</table>", self.index, flags=re.S)
        self.assertEqual(len(tables), 7, f"Expected 7 tables in index.html, found {len(tables)}")
        for idx, table in enumerate(tables, start=1):
            self.assertRegex(
                table,
                r'<caption\s+class="sr-only"\s+data-i18n="[^"]+"',
                f"Table #{idx} in index.html missing localized sr-only caption",
            )
            ths = re.findall(r"<th\b[^>]*>", table)
            self.assertGreater(len(ths), 0, f"Table #{idx} has no <th> headers")
            for th in ths:
                self.assertIn('scope="col"', th, f"Table #{idx} header missing scope='col': {th}")

    def test_theory_symbol_tables_have_caption_and_scope_col(self):
        zh = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(THEORY_JS))}).SECTIONS))")
        en = _node_eval(f"console.log(JSON.stringify(require({json.dumps(str(THEORY_EN_JS))}).SECTIONS_EN))")
        for lang, sections in (("zh", zh), ("en", en)):
            tables = []
            for sec in sections:
                tables.extend(re.findall(r"<table\b[^>]*>.*?</table>", sec["html"], flags=re.S))
            self.assertGreaterEqual(len(tables), 3, f"{lang}: expected at least 3 symbol tables")
            for idx, table in enumerate(tables, start=1):
                self.assertIn('<caption class="sr-only">', table, f"{lang} table #{idx} missing sr-only caption")
                ths = re.findall(r"<th\b[^>]*>", table)
                self.assertEqual(len(ths), 3)
                for th in ths:
                    self.assertIn('scope="col"', th, f"{lang} table #{idx} header missing scope='col': {th}")


class ChartAndLiveRegionTests(unittest.TestCase):
    def setUp(self):
        self.index = INDEX_HTML.read_text(encoding="utf-8")
        self.app_js = APP_JS.read_text(encoding="utf-8")
        self.styles_css = STYLES_CSS.read_text(encoding="utf-8")
        self.glass_css = GLASS_CSS.read_text(encoding="utf-8")

    def test_all_four_live_readouts_exist_with_polite_and_atomic(self):
        for elem_id in ("cos-hover-info", "pca-hover-info", "parity-hover-info", "cluster-hover-info"):
            match = re.search(rf'<span\b[^>]*id="{elem_id}"[^>]*>', self.index)
            self.assertIsNotNone(match, f"Missing live readout span #{elem_id}")
            tag = match.group(0)
            self.assertIn('aria-live="polite"', tag, f"#{elem_id} missing aria-live='polite'")
            self.assertIn('aria-atomic="true"', tag, f"#{elem_id} missing aria-atomic='true'")

    def test_shared_frontend_helpers_wired_to_all_sites(self):
        self.assertIn("function renderMoleculeSvg(", self.app_js)
        self.assertIn("function setChartSemantics(", self.app_js)
        self.assertIn("function bindAccessibleChart(", self.app_js)
        # 1 def + 6 call sites
        self.assertGreaterEqual(len(re.findall(r"\brenderMoleculeSvg\(", self.app_js)), 7)
        # 1 def + 4 charts
        self.assertGreaterEqual(len(re.findall(r"\bsetChartSemantics\(", self.app_js)), 5)
        self.assertGreaterEqual(len(re.findall(r"\bbindAccessibleChart\(", self.app_js)), 5)

    def test_svg_focus_visible_styles_present(self):
        for name, css in (("styles.css", self.styles_css), ("glass.css", self.glass_css)):
            self.assertIn(".viz-wrap svg rect:focus-visible", css, f"{name} missing rect:focus-visible")
            self.assertIn(".viz-wrap svg circle:focus-visible", css, f"{name} missing circle:focus-visible")
            self.assertIn(".viz-wrap svg .chart-mark.is-focused", css, f"{name} missing .chart-mark.is-focused")


if __name__ == "__main__":
    unittest.main()
