"""Unit tests for cooperative job cancellation, structured progress, and frontend wiring."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SERVER_PY = ROOT / "app" / "server.py"
INDEX_HTML = ROOT / "app" / "static" / "index.html"
APP_JS = ROOT / "app" / "static" / "app.js"

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


class StaticCancellationWiringTests(unittest.TestCase):
    """Dependency-free static guards verifying backend and frontend cancellation wiring."""

    def test_all_job_endpoints_use_unified_cancellable_helper(self):
        src = SERVER_PY.read_text(encoding="utf-8")
        for fn_name in (
            "start_encode",
            "start_train",
            "start_predict",
            "start_search",
            "start_cluster",
            "egmof_start_generate",
            "egmof_build_cif",
        ):
            m = re.search(rf"def {fn_name}\(.*?\n(?=@app\.|\Z)", src, flags=re.S)
            self.assertIsNotNone(m, f"missing endpoint {fn_name}")
            self.assertIn("_register_cancellable_job(", m.group(0), f"{fn_name} must register via _register_cancellable_job")

    def test_html_panels_have_cancel_buttons_and_progress_bars(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        for panel in ("encode", "train", "predict", "search", "cluster"):
            self.assertIn(f'id="btn-cancel-{panel}"', html, f"missing cancel button for {panel}")
        for prefix in ("encode", "train", "pred", "search", "cluster"):
            self.assertIn(f'id="{prefix}-progress-bar"', html, f"missing progress bar for {prefix}")
            self.assertIn(f'id="{prefix}-progress-text"', html, f"missing progress text for {prefix}")

    def test_poll_job_uses_recursive_timeout_and_reattach(self):
        js = APP_JS.read_text(encoding="utf-8")
        self.assertIn("sessionStorage", js)
        self.assertIn("reattachActiveJobs", js)
        m = re.search(r"function pollJob\(.*?\n  \}", js, flags=re.S)
        self.assertIsNotNone(m, "pollJob not found")
        body = m.group(0)
        self.assertIn("setTimeout", body)
        self.assertNotIn("setInterval", body)
        self.assertIn("inFlight", body)
        self.assertIn("POLL_MAX_RETRIES", body)


def _import_server_with_stubs():
    """Import app.server with lightweight stubs for heavy ML/chem libraries when absent."""
    saved: dict[str, types.ModuleType | None] = {}

    def _stub(name: str, mod: types.ModuleType) -> None:
        if name not in sys.modules:
            saved[name] = None
            sys.modules[name] = mod

    if "numpy" not in sys.modules and importlib.util.find_spec("numpy") is None:
        np_mod = types.ModuleType("numpy")
        np_mod.floating = float
        np_mod.isnan = lambda x: x != x
        np_mod.save = lambda path, arr: Path(path).write_bytes(b"NPY")
        np_mod.vstack = lambda chunks: [row for c in chunks for row in c]
        np_mod.array = lambda x, dtype=None: list(x)
        np_mod.flatnonzero = lambda mask: [i for i, v in enumerate(mask) if v]
        np_mod.linalg = types.SimpleNamespace(norm=lambda row: 1.0)
        _stub("numpy", np_mod)

    if "joblib" not in sys.modules and importlib.util.find_spec("joblib") is None:
        jb = types.ModuleType("joblib")
        jb.dump = lambda obj, path: Path(path).write_bytes(b"JOBLIB")
        jb.load = lambda path: None
        _stub("joblib", jb)

    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch = types.ModuleType("torch")
        torch.Tensor = type("Tensor", (), {})  # SciPy probes this when Torch is already imported.
        torch.__version__ = "0.0-test"
        torch.version = types.SimpleNamespace(cuda=None)
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
            empty_cache=lambda: None,
        )
        torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        _stub("torch", torch)

    if "rdkit" not in sys.modules and importlib.util.find_spec("rdkit") is None:
        rdkit = types.ModuleType("rdkit")
        chem = types.ModuleType("rdkit.Chem")
        chem.MolFromSmiles = lambda s: None
        chem.AllChem = types.SimpleNamespace()
        chem.Descriptors = types.SimpleNamespace()
        chem.rdMolDescriptors = types.SimpleNamespace()
        draw = types.ModuleType("rdkit.Chem.Draw")
        draw.rdMolDraw2D = types.SimpleNamespace()
        chem.Draw = draw
        rdkit.Chem = chem
        _stub("rdkit", rdkit)
        _stub("rdkit.Chem", chem)
        _stub("rdkit.Chem.Draw", draw)

    if "sklearn" not in sys.modules and importlib.util.find_spec("sklearn") is None:
        sk = types.ModuleType("sklearn")
        sk_metrics = types.ModuleType("sklearn.metrics")
        for fn in ("accuracy_score", "f1_score", "mean_absolute_error", "r2_score", "root_mean_squared_error"):
            setattr(sk_metrics, fn, lambda *a, **kw: 0.0)
        sk_ms = types.ModuleType("sklearn.model_selection")
        sk_ms.GroupKFold = object
        sk_ms.GroupShuffleSplit = object
        _stub("sklearn", sk)
        _stub("sklearn.metrics", sk_metrics)
        _stub("sklearn.model_selection", sk_ms)

    if "zao" not in sys.modules and importlib.util.find_spec("zao") is None:
        zao = types.ModuleType("zao")
        zao.__version__ = "0.0-test"
        zao.ZAOClassifier = object
        zao.ZAORegressor = object
        zao.ZAOTransformer = object
        zao.scaffold_groups = lambda smiles, **kw: [f"s{i}" for i in range(len(smiles))]
        pred = types.ModuleType("zao.predictors")
        est = types.ModuleType("zao.predictors.estimator")
        est.default_features = lambda **kw: None
        prep = types.ModuleType("zao.preprocess")
        std = types.ModuleType("zao.preprocess.standardize")
        std.standardize_smiles = lambda s: s
        _stub("zao", zao)
        _stub("zao.predictors", pred)
        _stub("zao.predictors.estimator", est)
        _stub("zao.preprocess", prep)
        _stub("zao.preprocess.standardize", std)

    server = importlib.import_module("app.server")
    return server, saved


@unittest.skipUnless(HAS_FASTAPI, "needs fastapi")
class ServerJobCancellationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls._saved_stubs = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        if "app.server" in sys.modules and cls._saved_stubs:
            sys.modules.pop("app.server", None)
        for name in cls._saved_stubs:
            sys.modules.pop(name, None)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orig_jobs_dir = self.server.JOBS_DIR
        self.orig_outputs_dir = self.server.OUTPUTS_DIR
        self.server.JOBS_DIR = Path(self.tmp.name) / "jobs"
        self.server.OUTPUTS_DIR = Path(self.tmp.name) / "outputs"
        self.server.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        self.server.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        self.server.JOBS_DIR = self.orig_jobs_dir
        self.server.OUTPUTS_DIR = self.orig_outputs_dir
        self.tmp.cleanup()

    def test_cancel_queued_job_drops_immediately_and_records_history(self):
        srv = self.server
        j1, ev1, t1 = srv._register_cancellable_job("encode", label="Job 1", engine="windows", params={"分子数": 10})
        j2, ev2, t2 = srv._register_cancellable_job(
            "train", label="Job 2", engine="windows", params={"模型": "m1"},
            replay={"model_name": "m1", "smiles": ["CCO"]},
        )
        j3, ev3, t3 = srv._register_cancellable_job("predict", label="Job 3", engine="windows", params={"分子数": 5})

        release_j1 = threading.Event()
        j1_running = threading.Event()
        j3_ran = threading.Event()
        j2_ran = False

        def w1():
            with srv._job_lock(t1):
                if not srv._begin_running_job(j1, ev1, t1):
                    return
                j1_running.set()
                release_j1.wait(3)
                srv._jobs[j1]["status"] = "done"
                srv._cleanup_job_handles(j1)

        def w2():
            nonlocal j2_ran
            with srv._job_lock(t2):
                if not srv._begin_running_job(j2, ev2, t2):
                    return
                j2_ran = True

        def w3():
            with srv._job_lock(t3):
                if not srv._begin_running_job(j3, ev3, t3):
                    return
                j3_ran.set()
                srv._jobs[j3]["status"] = "done"
                srv._cleanup_job_handles(j3)

        threads = [threading.Thread(target=fn) for fn in (w1, w2, w3)]
        for th in threads:
            th.start()
        self.assertTrue(j1_running.wait(2))
        time.sleep(0.05)

        # Verify GET /api/jobs/{j2} and GET /api/queue expose queue_position, cancellable, progress.
        j2_info = srv.get_job(j2)
        self.assertEqual(j2_info["status"], "queued")
        self.assertEqual(j2_info["queue_position"], 1)
        self.assertTrue(j2_info["cancellable"])
        self.assertIn("progress", j2_info)

        q_before = srv.get_queue()
        self.assertEqual(q_before["running"]["job_id"], j1)
        self.assertTrue(q_before["running"]["cancellable"])
        self.assertIn("progress", q_before["running"])
        self.assertEqual([q["job_id"] for q in q_before["queued"]], [j2, j3])

        # Cancel queued j2 -> immediately removed from queue & recorded in history.
        res = srv.cancel_job(j2)
        self.assertEqual(res, {"ok": True, "status": "cancelled"})

        q_after = srv.get_queue()
        self.assertEqual([q["job_id"] for q in q_after["queued"]], [j3])
        self.assertEqual(q_after["queued"][0]["queue_position"], 1)

        hist = srv.job_history.load_record(srv.JOBS_DIR, j2)
        self.assertIsNotNone(hist)
        self.assertEqual(hist["status"], "cancelled")
        self.assertEqual(hist["replay"], {"model_name": "m1", "smiles": ["CCO"]})

        # Cancel idempotency on already-cancelled job.
        self.assertEqual(srv.cancel_job(j2), {"ok": True, "status": "cancelled"})

        release_j1.set()
        for th in threads:
            th.join(3)
        self.assertFalse(j2_ran)
        self.assertTrue(j3_ran.is_set())

    def test_cancel_running_job_transitions_to_cancelling_and_skips_partial_outputs(self):
        srv = self.server
        started = threading.Event()
        chunk_gate = threading.Event()
        chunks_processed = 0

        class FakeTransformer:
            def transform(self, batch):
                nonlocal chunks_processed
                chunks_processed += 1
                started.set()
                chunk_gate.wait(2)
                return [[1.0, 0.0, 0.0, 0.0] for _ in batch]

        orig_get_tf = srv.get_windows_transformer
        srv.get_windows_transformer = lambda *a, **kw: FakeTransformer()
        try:
            req = srv.EncodeRequest(
                engine="windows",
                smiles=["CCO"] * 40,
                batch_size=16,
                chunk_size=16,
                save_prefix="cancel_test",
            )
            resp = srv.start_encode(req)
            job_id = resp["job_id"]

            self.assertTrue(started.wait(2), "encode worker did not start")
            cancel_res = srv.cancel_job(job_id)
            self.assertEqual(cancel_res, {"ok": True, "status": "cancelling"})
            # Second cancel call while cancelling is idempotent.
            self.assertEqual(srv.cancel_job(job_id), {"ok": True, "status": "cancelling"})

            chunk_gate.set()

            deadline = time.time() + 3.0
            while time.time() < deadline:
                if srv.get_job(job_id)["status"] == "cancelled":
                    break
                time.sleep(0.02)

            final = srv.get_job(job_id)
            self.assertEqual(final["status"], "cancelled")
            self.assertFalse(final["cancellable"])
            # Stopped at chunk boundary (1 chunk out of 3).
            self.assertEqual(chunks_processed, 1)
            # No partial .npy or .csv files written.
            self.assertEqual(list(srv.OUTPUTS_DIR.glob("cancel_test*")), [])
        finally:
            srv.get_windows_transformer = orig_get_tf


    def test_cancel_training_preserves_an_existing_model(self):
        srv = self.server
        model_dir = Path(self.tmp.name) / "models"
        model_dir.mkdir()
        model = model_dir / "existing.joblib"
        signature = srv.signature_path_for(model)
        metadata = model_dir / "existing.meta.json"
        old_files = {model: b"model", signature: b"signature", metadata: b"metadata"}
        for path, contents in old_files.items():
            path.write_bytes(contents)
        fit_started = threading.Event()
        fit_release = threading.Event()

        class BlockingEstimator:
            def fit(self, smiles, targets):
                fit_started.set()
                fit_release.wait(3)

        with (
            mock.patch.object(srv, "MODELS_DIR", model_dir),
            mock.patch.object(srv, "scaffold_groups", return_value=[0, 1]),
            mock.patch.object(srv, "ZAORegressor", return_value=BlockingEstimator()),
            mock.patch.object(srv, "default_features", return_value=[]),
        ):
            req = srv.TrainRequest(
                smiles=["CCO", "c1ccccc1"], y=[1.0, 2.0], cv=2,
                use_zao=False, use_mordred=False, model_name="existing",
            )
            job_id = srv.start_train(req)["job_id"]
            try:
                self.assertTrue(fit_started.wait(2))
                self.assertEqual(srv.cancel_job(job_id)["status"], "cancelling")
            finally:
                fit_release.set()
            deadline = time.monotonic() + 3
            while srv.get_job(job_id)["status"] != "cancelled" and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(srv.get_job(job_id)["status"], "cancelled")
            self.assertEqual({path: path.read_bytes() for path in old_files}, old_files)


if __name__ == "__main__":
    unittest.main()
