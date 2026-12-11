"""Optional Chromium interaction regressions using the real UI and controlled API responses."""

from __future__ import annotations

import re
import shutil
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


STATIC = Path(__file__).resolve().parents[1] / "app" / "static"


@unittest.skipUnless(sync_playwright, "install Playwright to run browser regressions")
class FrontendBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.addClassCleanup(cls.playwright.stop)
        chromium = shutil.which("chromium") or shutil.which("chromium-browser")
        try:
            cls.browser = cls.playwright.chromium.launch(executable_path=chromium, headless=True)
        except Error as exc:
            raise unittest.SkipTest(f"a Playwright-compatible Chromium is needed: {exc}") from exc
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.context = self.browser.new_context()
        self.addCleanup(self.context.close)
        self.context.add_init_script("localStorage.setItem('zao-lang', 'en')")
        self.page = self.context.new_page()
        self.page.set_default_timeout(5000)
        self.errors = []
        self.inspect_inputs = []
        self.search_inputs = []
        self.queue = {"running": None, "queued": [], "background": [], "total": 0, "active_total": 0}
        self.records = []
        self.hold_molecule_page = False
        self.held_molecule_page = None
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.route("http://workbench.test/**", self.route)
        self.page.goto("http://workbench.test/")
        expect(self.page.locator("#zao-version-pill")).to_have_text("v0.6.0")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def route(self, route):
        url = urlsplit(route.request.url)
        path = url.path
        if path == "/":
            return route.fulfill(path=STATIC / "index.html")
        if path.startswith("/static/"):
            return route.fulfill(path=STATIC / path.removeprefix("/static/"))
        if path == "/api/system":
            return route.fulfill(json={"workbench_version": "0.6.0", "windows": {"zao": "0.1.0"},
                                       "ram": {"avail_gb": 8, "total_gb": 16}})
        if path == "/api/system/telemetry":
            return route.fulfill(json={"windows": {"zao": "0.1.0"}, "ram": {"avail_gb": 8, "total_gb": 16}})
        if path in ("/api/presets", "/api/egmof/status"):
            return route.fulfill(json={})
        if path == "/api/queue":
            return route.fulfill(json=self.queue)
        if path == "/api/history":
            stats = {"total": len(self.records), "by_status": {}, "by_kind": {}, "total_runtime_sec": 0}
            return route.fulfill(json={"stats": stats, "records": self.records})
        if path.startswith("/api/history/") and route.request.method == "DELETE":
            job_id = path.removeprefix("/api/history/")
            self.records = [r for r in self.records if r.get("job_id") != job_id]
            return route.fulfill(json={"removed": True})
        if path == "/api/shutdown" and route.request.method == "POST":
            return route.fulfill(json={"ok": True})
        if path == "/api/parse-csv":
            return route.fulfill(json={
                "columns": ["name", "smiles"], "smiles_col": "smiles", "row_count": 2,
                "rows": [{"name": '#Label, "A"', "smiles": "CC"}, {"name": "Plain", "smiles": "CO"}],
            })
        if path == "/api/inspect":
            self.inspect_inputs.append(route.request.post_data_json)
            return route.fulfill(status=503, json={"detail": "Preview response controlled by test"})
        if path == "/api/libraries":
            return route.fulfill(json={"libraries": [
                {"stem": stem, "usable": True, "n_molecules": 401, "dim": 2, "size_kb": 1, "mtime": ""}
                for stem in ("first", "second")
            ]})
        if path.endswith("/molecules"):
            stem = path.split("/")[-2]
            offset = int(parse_qs(url.query).get("offset", [0])[0])
            count = {0: 1, 200: 1}.get(offset, 0)
            response = {
                "library": stem, "offset": offset, "total": 401, "filtered_total": 401, "has_more": offset < 400,
                "molecules": [{"index": offset, "name": f"{stem} {offset}", "ok": True}] if count else [],
            }
            if self.hold_molecule_page:
                self.held_molecule_page = (route, response)
                return
            return route.fulfill(json=response)
        if path == "/api/search":
            self.search_inputs.append(route.request.post_data_json)
            return route.fulfill(status=409, json={"detail": "Search submission recorded by test"})
        if path == "/api/jobs/fifo":
            return route.fulfill(json={"kind": "encode", "status": "running", "logs": ["One log line"]})
        if path == "/api/jobs/background":
            return route.fulfill(json={"kind": "cluster", "status": "running", "logs": ["Background log line"]})
        return route.fulfill(status=404, json={"detail": "Absent in browser test"})

    def test_quoted_import_round_trips_and_draft_flushes_on_reload(self):
        with self.page.expect_response(lambda response: response.url.endswith("/api/inspect")):
            self.page.locator("#encode-file-input").set_input_files({
                "name": "labels.csv", "mimeType": "text/csv", "buffer": b'name,smiles\n"#Label, ""A""",CC\nPlain,CO\n',
            })
        draft = self.page.locator("#encode-smiles-input")
        expect(draft).to_have_value('"#Label, ""A""",CC\nPlain,CO')
        self.assertEqual(self.inspect_inputs[-1], {"names": ['#Label, "A"', "Plain"], "smiles": ["CC", "CO"]})
        draft.fill("New draft,CC")
        self.page.reload()
        expect(draft).to_have_value("New draft,CC")
        draft.fill("é" * (100 * 1024 + 1))
        expect(self.page.locator("#session-save-text")).to_contain_text("200 KiB")

    def test_library_switch_blocks_a_stale_query_and_replay_loads_exact_page(self):
        self.page.locator("#tab-btn-search").click()
        select = self.page.locator("#search-query-index")
        expect(select).to_have_value("0")
        self.hold_molecule_page = True
        self.page.locator("#search-library").select_option("second")
        expect(select).to_be_disabled()
        self.page.locator("#btn-run-search").click()
        self.assertEqual(self.search_inputs, [])
        route, response = self.held_molecule_page
        self.hold_molecule_page = False
        route.fulfill(json=response)
        expect(select).to_have_value("0")

        self.records = [{
            "job_id": "stored-search", "kind": "search", "status": "done",
            "replay": {"library": "second", "query_mode": "library", "query_index": 200},
        }]
        self.page.locator("#tab-btn-history").click()
        self.page.locator("details[data-id='stored-search'] > summary").click()
        with self.page.expect_response(lambda response: response.url.endswith("/api/search")):
            self.page.locator("[data-replay-run='stored-search']").click()
        expect(select).to_have_value("200")
        self.assertEqual(self.search_inputs[-1]["query_index"], 200)

        self.records[0]["replay"]["library"] = "removed"
        self.page.locator("#tab-btn-history").click()
        self.page.locator("details[data-id='stored-search'] > summary").click()
        self.page.locator("[data-replay-run='stored-search']").click()
        expect(self.page.locator("#global-toast")).to_have_text("Library unavailable: removed")
        self.assertEqual(len(self.search_inputs), 1)

    def test_queue_updates_progress_without_replacing_focused_log_button(self):
        self.queue = {
            "running": {"job_id": "fifo", "kind": "encode", "label": "FIFO task", "job_status": "running", "progress": {"percent": 4}, "running_sec": 2},
            "queued": [],
            "background": [{"job_id": "background", "kind": "cluster", "label": "Background task", "job_status": "running"}],
            "total": 1, "active_total": 2,
        }
        self.page.locator("#tab-btn-history").click()
        toggle = self.page.locator("#btn-queue-toggle-log")
        toggle.focus()
        self.page.keyboard.press("Enter")
        expect(toggle).to_have_attribute("aria-expanded", "true")
        expect(self.page.locator("#queue-running-log-box")).to_have_text("One log line")
        expect(self.page.locator("#queue-background-list")).to_contain_text("Background task")
        expect(self.page.locator("#nav-queue-badge")).to_have_text("2")
        self.queue["running"]["progress"]["percent"] = 15
        self.page.locator("#btn-refresh-history").evaluate("button => button.click()")
        expect(self.page.locator("#queue-now-caption")).to_have_text("15%")
        expect(toggle).to_be_focused()

    def test_shortcut_help_moves_focus_and_restores_it(self):
        # Pressing bare '?' while focused on a button, link, or tab must NOT open #shortcut-popover
        self.page.locator("#btn-run-encode").focus()
        self.page.keyboard.press("?")
        expect(self.page.locator("#shortcut-popover")).to_have_class(re.compile(r"\bhidden\b"))
        self.page.locator("#tab-btn-encode").focus()
        self.page.keyboard.press("?")
        expect(self.page.locator("#shortcut-popover")).to_have_class(re.compile(r"\bhidden\b"))

        # Alt+/ opens and closes #shortcut-popover reliably
        self.page.keyboard.press("Alt+/")
        expect(self.page.locator("#shortcut-popover")).not_to_have_class(re.compile(r"\bhidden\b"))
        expect(self.page.locator("#btn-close-shortcuts")).to_be_focused()
        self.page.keyboard.press("Alt+/")
        expect(self.page.locator("#shortcut-popover")).to_have_class(re.compile(r"\bhidden\b"))
        expect(self.page.locator("#btn-shortcuts-help")).to_be_focused()

        # Click open + Escape closes and returns focus to #btn-shortcuts-help
        self.page.locator("#btn-shortcuts-help").click()
        expect(self.page.locator("#btn-close-shortcuts")).to_be_focused()
        self.page.keyboard.press("Escape")
        expect(self.page.locator("#btn-shortcuts-help")).to_be_focused()
        self.page.keyboard.press("Alt+5")
        expect(self.page.locator("#tab-btn-scaffold")).to_be_focused()

    def test_scrollable_regions_are_focusable(self):
        self.queue = {
            "running": {"job_id": "fifo", "kind": "encode", "label": "FIFO task", "job_status": "running", "progress": {"percent": 4}, "running_sec": 2},
            "queued": [],
            "background": [],
            "total": 1, "active_total": 1,
        }
        counts = self.page.evaluate("""() => {
            const wraps = Array.from(document.querySelectorAll('.table-wrap'));
            const logs = Array.from(document.querySelectorAll('.log-box'));
            return {
                wrapCount: wraps.length,
                wrapAllZero: wraps.every(el => el.getAttribute('tabindex') === '0'),
                logCount: logs.length,
                logAllZero: logs.every(el => el.getAttribute('tabindex') === '0'),
            };
        }""")
        self.assertEqual(counts, {"wrapCount": 7, "wrapAllZero": True, "logCount": 7, "logAllZero": True})

        self.page.locator("#tab-btn-history").click()
        self.page.locator("#btn-queue-toggle-log").click()
        qlog = self.page.locator("#queue-running-log-box")
        expect(qlog).to_have_attribute("tabindex", "0")
        qlog.focus()
        expect(qlog).to_be_focused()

    def test_recommendation_dismiss_restores_focus_inside_panel(self):
        cases = [
            ("tab-btn-encode", "panel-encode", "encode-rec-card", "btn-dismiss-encode-rec"),
            ("tab-btn-train", "panel-train", "train-rec-card", "btn-dismiss-train-rec"),
            ("tab-btn-cluster", "panel-cluster", "cluster-rec-card", "btn-dismiss-cluster-rec"),
        ]
        for tab_id, panel_id, card_id, dismiss_id in cases:
            with self.subTest(card=card_id):
                self.page.locator(f"#{tab_id}").click()
                self.page.evaluate(f"document.getElementById('{card_id}').classList.remove('hidden')")
                btn = self.page.locator(f"#{dismiss_id}")
                btn.focus()
                self.page.keyboard.press("Enter")
                expect(self.page.locator(f"#{card_id}")).to_have_class(re.compile(r"\bhidden\b"))
                state = self.page.evaluate(f"""() => {{
                    const panel = document.getElementById('{panel_id}');
                    const active = document.activeElement;
                    return {{
                        isBody: active === document.body,
                        inPanel: Boolean(active && panel && panel.contains(active)),
                        tag: active ? active.tagName : null,
                    }};
                }}""")
                self.assertFalse(state["isBody"], f"Focus dropped to BODY after dismissing {card_id}")
                self.assertTrue(state["inPanel"], f"Focus not inside {panel_id} after dismissing {card_id}: {state}")

    def test_history_replay_and_queue_inspect_focus_destination_panel(self):
        replay_cases = [
            ("rec-enc", "encode", {"save_prefix": "demo"}, "panel-encode"),
            ("rec-scaf", "scaffold", {"scaffold_type": "bemis_murcko"}, "panel-scaffold"),
            ("rec-eggen", "egmof_generate", {"num_samples": 4}, "panel-egmof"),
            ("rec-egcif", "egmof_cif", {"opt_engine": "uff"}, "panel-egmof"),
        ]
        self.records = [
            {"job_id": jid, "kind": kind, "status": "done", "replay": replay}
            for jid, kind, replay, _ in replay_cases
        ]
        for jid, _, _, expected_panel in replay_cases:
            with self.subTest(job_id=jid):
                self.page.locator("#tab-btn-history").click()
                self.page.locator(f"details[data-id='{jid}'] > summary").click()
                self.page.locator(f"[data-replay-load='{jid}']").click()
                expect(self.page.locator(f"#{expected_panel}")).to_be_focused()

        # inspectQueueJobLog focuses destination panel
        self.queue = {
            "running": None,
            "queued": [],
            "background": [{"job_id": "background", "kind": "cluster", "label": "Background task", "job_status": "running"}],
            "total": 0, "active_total": 1,
        }
        self.page.locator("#tab-btn-history").click()
        self.page.locator("#btn-refresh-history").click()
        self.page.locator("[data-queue-inspect='background']").click()
        expect(self.page.locator("#panel-cluster")).to_be_focused()

    def test_history_row_deletion_restores_focus_deterministically(self):
        self.records = [
            {"job_id": "row-1", "kind": "encode", "status": "done", "replay": {"save_prefix": "a"}},
            {"job_id": "row-2", "kind": "encode", "status": "done", "replay": {"save_prefix": "b"}},
            {"job_id": "row-3", "kind": "encode", "status": "done", "replay": {"save_prefix": "c"}},
        ]
        self.page.locator("#tab-btn-history").click()

        # Delete first row -> focus moves to replacement row at index 0 (row-2)
        self.page.locator("details[data-id='row-1'] > summary").click()
        self.page.locator("[data-del='row-1']").click()
        expect(self.page.locator("[data-del='row-2']")).to_be_focused()

        # Delete last row (row-3) -> focus moves to previous remaining row (row-2)
        self.page.locator("details[data-id='row-3'] > summary").click()
        self.page.locator("[data-del='row-3']").click()
        expect(self.page.locator("[data-del='row-2']")).to_be_focused()

        # Delete final remaining row (row-2) -> focus moves to #panel-history
        self.page.locator("[data-del='row-2']").click()
        expect(self.page.locator("#panel-history")).to_be_focused()

    def test_theory_toc_and_anchor_focus_target_article(self):
        self.page.locator("#tab-btn-theory").click()
        toc_link = self.page.locator("#theory-toc .toc-item").nth(2)
        target_id = "th-" + toc_link.get_attribute("data-toc")
        toc_link.click()
        expect(self.page.locator(f"#{target_id}")).to_be_focused()

        internal_link = self.page.locator('#theory-body a[href^="#th-"]').first
        if internal_link.count() > 0:
            anchor_id = internal_link.get_attribute("href").lstrip("#")
            internal_link.click()
            expect(self.page.locator(f"#{anchor_id}")).to_be_focused()

    def test_shutdown_focuses_shutdown_heading(self):
        self.page.on("dialog", lambda dialog: dialog.accept())
        self.page.locator("#btn-shutdown").click()
        heading = self.page.locator("#shutdown-heading")
        expect(heading).to_be_visible()
        expect(heading).to_be_focused()

    def test_main_panels_fit_narrow_viewport(self):
        self.page.set_viewport_size({"width": 390, "height": 844})
        tab_ids = self.page.get_by_role("tab").evaluate_all("elements => elements.map(element => element.id)")
        for tab_id in tab_ids:
            with self.subTest(tab=tab_id):
                self.page.locator(f"#{tab_id}").click()
                self.assertTrue(self.page.evaluate("""() => {
                    const main = document.querySelector('main');
                    return document.documentElement.scrollWidth <= innerWidth && main.scrollWidth <= main.clientWidth;
                }"""))


if __name__ == "__main__":
    unittest.main()
