"""Exercise the real Studio iframe, Rust WebAssembly and panel handoffs offline."""

import csv
import shutil
import unittest
from pathlib import Path
from urllib.parse import urlsplit

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
DRAFT = "Seed,CCO\nRepeat,OCC\nNear,CCN\nRing,c1ccccc1\nBroken,BAD"


def analysis_fixture(request):
    # Synthetic fingerprints make MaxMin deterministic. Ring has no bits in
    # common with Seed, while Near shares two and Repeat is a canonical duplicate.
    bits = {"CCO": [0, 63, 2047], "CCN": [0, 64, 2047], "c1ccccc1": [12, 21]}
    rows = []
    first = {}
    for i, item in enumerate(request["molecules"]):
        row = {**item, "index": i, "valid": False}
        rows.append(row)
        canonical = "CCO" if item["smiles"] == "OCC" else item["smiles"]
        if canonical == "BAD":
            row["error"] = "Invalid structure."
            continue
        row.update(
            valid=True, canonical=canonical, formula="Test", inchi="", inchikey="", charge=0,
            mw=46 + i, exact_mass=46 + i, logp=i / 2, tpsa=20, hbd=1, hba=1, rotors=0, fsp3=1,
            heavy_atoms=3, scaffold="", unspecified_stereo=0, alerts=[], lipinski_violations=0,
            qed=0.5, similarity=None, bits=bits.get(canonical, [32]), duplicate_of=first.get(canonical),
            match="N" in canonical if request.get("smarts") else None, matched_atoms=[],
            svg='<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>',
        )
        first.setdefault(canonical, i)
    return {"rows": rows}


@unittest.skipUnless(sync_playwright, "install Playwright to run Studio interactions")
class StudioBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        executable = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = pw.chromium.launch(executable_path=executable, headless=True)
        except Error as exc:
            raise unittest.SkipTest(f"Playwright Chromium unavailable: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.errors = []
        self.batches = []
        self.lookups = []
        self.wasm_requests = 0
        self.page = self.browser.new_page(viewport={"width": 1400, "height": 1000})
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(6000)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.route("**/*", self.serve)
        self.page.goto("http://workbench.test/?lang=en")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.8.0")
        self.draft = self.page.locator("#encode-smiles-input")
        self.draft.fill(DRAFT)
        self.page.locator("#btn-studio-encode").click()
        self.studio = self.page.frame_locator("#studio-frame")
        self.rows = self.studio.locator("#rows tr")
        expect(self.rows).to_have_count(5)
        self.assertTrue(self.batches[0]["fingerprints"])
        self.assertNotIn("Seed", self.page.locator("#studio-frame").get_attribute("src"))
        self.assertEqual(self.batches[0]["molecules"], [
            dict(zip(("name", "smiles"), line.split(","))) for line in DRAFT.splitlines()
        ])

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def serve(self, route):
        req = route.request
        url = urlsplit(req.url)
        if url.netloc != "workbench.test":
            self.errors.append(req.url)
            return route.abort()
        path = url.path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path == "/static/space.wasm":
            self.wasm_requests += 1
            return route.fulfill(path=STATIC / "space.wasm", content_type="application/wasm")
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path in ("/api/system", "/api/system/telemetry"):
            return route.fulfill(json={"workbench_version": "0.8.0", "windows": {"zao": "0.1.0"},
                                       "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/queue":
            return route.fulfill(json={"running": None, "queued": [], "background": [], "total": 0, "active_total": 0})
        if path == "/api/inspect":
            return route.fulfill(json={"items": [], "inspected": 0, "total_received": 0})
        if path == "/api/studio/analyze":
            self.batches.append(req.post_data_json)
            return route.fulfill(json=analysis_fixture(self.batches[-1]))
        if path == "/api/studio/lookup":
            self.lookups.append((req.method, req.headers.get("x-zao-lookup"), req.post_data_json))
            return route.fulfill(json={"molecules": [{
                "source": "chembl", "id": "CHEMBL25", "name": "Aspirin", "inchikey": "",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O", "url": "https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL25",
            }]})
        if path in ("/api/presets", "/api/egmof/status"):
            return route.fulfill(json={})
        return route.fulfill(status=404, json={"detail": "Not mocked"})

    def test_select_visible_unique_valid_rows_and_append_to_existing_draft(self):
        # A message sent from the outer page is not a Studio handoff.
        self.page.evaluate("""window.postMessage({kind:'studio-import', target:'encode',
            molecules:[{name:'Unrelated',smiles:'N'}]}, location.origin)""")
        expect(self.rows.filter(has_text="Broken").get_by_role("checkbox")).to_be_disabled()
        self.studio.locator("#unique").check()
        expect(self.rows.filter(has_text="Repeat")).to_have_count(0)
        self.studio.locator("#all").check()
        expect(self.studio.locator("#rows input:checked")).to_have_count(3)
        self.studio.locator("#target").select_option("encode")
        self.studio.locator("#send").click()
        expect(self.page.locator("#studio-shell")).to_be_hidden()
        result = self.draft.input_value()
        self.assertTrue(result.startswith(DRAFT + "\n"))
        self.assertCountEqual(result[len(DRAFT):].split(), ["Seed_2,CCO", "Near_2,CCN", "Ring_2,c1ccccc1"])

    def test_wasm_maxmin_exports_distinct_picks_only(self):
        # The on-bit intersection is {0,2047}, the union {0,63,64,2047}.
        expect(self.rows.filter(has_text="Near").locator("td").nth(2)).to_have_text("0.500")
        self.studio.locator("#k").fill("2")
        self.studio.locator("#pick").click()
        chosen = self.studio.locator("#rows tr:has(input:checked)")
        expect(chosen).to_have_count(2)
        expect(chosen.filter(has_text="Seed")).to_have_count(1)
        expect(chosen.filter(has_text="Ring")).to_have_count(1)
        self.assertEqual(self.wasm_requests, 1)
        with self.page.expect_download() as export:
            self.studio.locator("#download").click()
        with export.value.path().open(encoding="utf-8-sig", newline="") as table:
            self.assertCountEqual([row["name"] for row in csv.DictReader(table)], ["Seed", "Ring"])
        self.assertEqual(len(self.batches), 1)

    def test_smart_query_reanalyzes_while_text_filter_stays_local(self):
        self.studio.locator("#find").fill("near")
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("Near")
        self.assertEqual(len(self.batches), 1)
        self.studio.locator("#find").press("Enter")
        expect(self.rows).to_have_count(1)
        self.studio.locator("#unique").check()
        self.studio.locator("#find").clear()
        expect(self.rows).to_have_count(4)
        self.studio.locator("#smarts").fill("[#7]")
        self.studio.locator("#search button").click()
        expect(self.studio.locator("#matches")).to_be_checked()
        expect(self.studio.locator("#unique")).to_be_checked()
        expect(self.rows).to_have_count(1)
        expect(self.rows).to_contain_text("Near")
        self.assertEqual(self.batches[-1]["smarts"], "[#7]")
        self.assertEqual(self.lookups, [])

    def test_only_explicit_catalog_query_leaves_the_local_filter(self):
        self.studio.locator("#catalog").click()
        self.studio.locator("#provider").select_option("chembl")
        self.studio.locator("#keyword").fill("CHEMBL25")
        self.assertEqual(self.lookups, [])
        self.studio.locator("#lookup-form button").click()
        expect(self.studio.locator("#hits")).to_contain_text("Aspirin")
        self.assertEqual(self.lookups, [("POST", "chembl", {"source": "chembl", "query": "CHEMBL25"})])
        expect(self.rows).to_have_count(5)
        self.studio.locator("#hits button").click()
        expect(self.rows.filter(has_text="Aspirin")).to_have_count(1)
        self.assertEqual(len(self.lookups), 1)
        expect(self.draft).to_have_value(DRAFT)
