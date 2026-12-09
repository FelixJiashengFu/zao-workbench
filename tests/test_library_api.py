"""End-to-end tests for the search / cluster / queue / history endpoints.

``app.server`` imports torch and the ``zao`` package at module scope. These
tests replace both with tiny stand-ins (the fake encoder turns a 2,048-bit
Morgan fingerprint into the embedding), so the real FastAPI routes, RDKit
rendering and numpy maths run without GPU weights. Skipped automatically when
fastapi / httpx / rdkit / numpy are not installed.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NEEDED = ("fastapi", "httpx", "rdkit", "numpy", "joblib", "sklearn")
HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in NEEDED)


def install_stubs() -> None:
    """Register fake ``torch`` and ``zao`` modules before app.server is imported."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    if "zao" in sys.modules and getattr(sys.modules["zao"], "_IS_TEST_STUB", False):
        return

    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})  # scipy's array-API shim probes this
    torch.__version__ = "0.0-test"
    torch.version = types.SimpleNamespace(cuda=None)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        empty_cache=lambda: None,
    )
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    sys.modules["torch"] = torch

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    class ZAOTransformer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def transform(self, smiles):
            out = np.full((len(smiles), 2048), np.nan, dtype=np.float32)
            for i, smi in enumerate(smiles):
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    out[i] = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)
            return out

    zao = types.ModuleType("zao")
    zao._IS_TEST_STUB = True
    zao.__version__ = "0.0-test"
    zao.ZAOTransformer = ZAOTransformer
    zao.ZAORegressor = zao.ZAOClassifier = object
    zao.scaffold_groups = lambda smiles, scaffold="generic": list(range(len(smiles)))
    predictors = types.ModuleType("zao.predictors")
    estimator = types.ModuleType("zao.predictors.estimator")
    estimator.default_features = lambda *a, **k: []
    preprocess = types.ModuleType("zao.preprocess")
    standardize = types.ModuleType("zao.preprocess.standardize")
    standardize.standardize_smiles = lambda smi: (
        Chem.MolToSmiles(Chem.MolFromSmiles(smi)) if Chem.MolFromSmiles(smi) is not None else None
    )
    for name, mod in {
        "zao": zao,
        "zao.predictors": predictors,
        "zao.predictors.estimator": estimator,
        "zao.preprocess": preprocess,
        "zao.preprocess.standardize": standardize,
    }.items():
        sys.modules[name] = mod


LIBRARY = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Salicylic acid", "O=C(O)c1ccccc1O"),
    ("Methyl salicylate", "COC(=O)c1ccccc1O"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("Naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
    ("Ketoprofen", "CC(C(=O)O)c1cccc(C(=O)c2ccccc2)c1"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("Theophylline", "Cn1c(=O)c2[nH]cnc2n(C)c1=O"),
    ("Theobromine", "Cn1cnc2c1c(=O)[nH]c(=O)n2C"),
    ("Diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"),
    ("Lorazepam", "O=C1NC(O)N=C(c2ccccc2Cl)c2cc(Cl)ccc21"),
    ("Nordazepam", "O=C1CN=C(c2ccccc2)c2cc(Cl)ccc2N1"),
]


@unittest.skipUnless(HAS_DEPS, "needs fastapi, httpx, rdkit, numpy, joblib, sklearn")
class LibraryApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        install_stubs()
        from fastapi.testclient import TestClient

        from app import server

        cls.server = server
        cls.tmp = Path(tempfile.mkdtemp(prefix="zao-api-"))
        # Point outputs/ and jobs/ at a scratch folder so tests never touch real runs.
        cls._orig = (server.OUTPUTS_DIR, server.JOBS_DIR)
        server.OUTPUTS_DIR = cls.tmp / "outputs"
        server.JOBS_DIR = cls.tmp / "jobs"
        server.OUTPUTS_DIR.mkdir()
        server.JOBS_DIR.mkdir()
        server._library_cache.clear()
        cls.client = TestClient(server.app, base_url="http://127.0.0.1")

        # Build a library the same way /api/encode does.
        job = cls.wait(cls.client.post("/api/encode", json={
            "smiles": [s for _, s in LIBRARY] + ["not_a_smiles"],
            "names": [n for n, _ in LIBRARY] + ["Broken"],
            "save_prefix": "testlib",
        }).json()["job_id"])
        assert job["status"] == "done", job
        cls.stem = Path(job["result"]["output_npy_name"]).stem

    @classmethod
    def tearDownClass(cls):
        cls.server.OUTPUTS_DIR, cls.server.JOBS_DIR = cls._orig
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def wait(cls, job_id: str, timeout: float = 30.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = cls.client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("done", "error", "cancelled"):
                return job
            time.sleep(0.05)
        raise AssertionError(f"job {job_id} did not finish")

    def test_library_is_discovered(self):
        data = self.client.get("/api/libraries").json()
        lib = next(it for it in data["libraries"] if it["stem"] == self.stem)
        self.assertTrue(lib["usable"])
        self.assertEqual(lib["n_molecules"], len(LIBRARY) + 1)
        self.assertEqual(lib["dim"], 2048)

    def test_in_library_search_ranks_analogues_first(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_index": 0, "top_k": 3,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"]
        names = [h["name"] for h in res["hits"]]
        self.assertNotIn("Aspirin", names, "exclude_self should drop the query")
        self.assertIn(names[0], {"Salicylic acid", "Methyl salicylate"})
        scores = [h["score"] for h in res["hits"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(res["hits"][0]["svg"].lstrip().startswith(("<?xml", "<svg")))
        self.assertTrue((self.server.OUTPUTS_DIR / res["output_csv_name"]).is_file())

    def test_new_molecule_search_goes_through_the_queue(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_smiles": "Cn1cnc2c1c(=O)n(CC)c(=O)n2C", "top_k": 3,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertTrue(job["result"]["query_is_new"])
        top = {h["name"] for h in job["result"]["hits"]}
        self.assertTrue(top <= {"Caffeine", "Theophylline", "Theobromine"}, top)

    def test_failed_rows_are_never_returned(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_index": 0, "top_k": 50, "render_svg": False,
        }).json()["job_id"])
        self.assertNotIn("Broken", [h["name"] for h in job["result"]["hits"]])
        self.assertEqual(job["result"]["returned"], len(LIBRARY) - 1)

    def test_min_score_filters(self):
        job = self.wait(self.client.post("/api/search", json={
            "library": self.stem, "query_index": 0, "top_k": 50, "min_score": 0.99, "render_svg": False,
        }).json()["job_id"])
        self.assertEqual(job["result"]["returned"], 0)

    def test_bad_requests_are_rejected(self):
        self.assertEqual(self.client.post("/api/search", json={"library": self.stem}).status_code, 400)
        self.assertEqual(self.client.post("/api/search", json={"library": "../etc", "query_index": 0}).status_code, 400)
        self.assertEqual(self.client.post("/api/search", json={"library": self.stem, "query_index": 999}).status_code, 400)
        self.assertEqual(self.client.post("/api/cluster", json={"library": self.stem, "k": 40}).status_code, 400)

    def test_cluster_separates_chemical_families(self):
        job = self.wait(self.client.post("/api/cluster", json={
            "library": self.stem, "k": 4, "pick_count": 4, "seed": 0, "n_init": 8,
        }).json()["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        res = job["result"]
        self.assertEqual(res["n_molecules"], len(LIBRARY))
        self.assertEqual(sum(c["size"] for c in res["clusters"]), len(LIBRARY))
        self.assertIsNotNone(res["silhouette"])
        # The three xanthines must land in one cluster.
        by_name = {p["name"]: p["c"] for p in res["pca"]["points"]}
        self.assertEqual(len({by_name["Caffeine"], by_name["Theophylline"], by_name["Theobromine"]}), 1)
        self.assertEqual(len(res["picked"]), 4)
        self.assertEqual(len({p["index"] for p in res["picked"]}), 4)
        self.assertTrue((self.server.OUTPUTS_DIR / res["output_csv_name"]).is_file())

    def test_history_records_runs_and_can_be_deleted(self):
        job_id = self.client.post("/api/search", json={"library": self.stem, "query_index": 3, "top_k": 2}).json()["job_id"]
        self.wait(job_id)
        data = self.client.get("/api/history?kind=search").json()
        ids = [r["job_id"] for r in data["records"]]
        self.assertIn(job_id, ids)
        rec = self.client.get(f"/api/history/{job_id}").json()
        self.assertEqual(rec["kind_label"], "相似性检索")
        self.assertEqual(rec["status"], "done")
        self.assertTrue(any(o["name"].startswith("search_") for o in rec["outputs"]))
        self.assertEqual(self.client.delete(f"/api/history/{job_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/history/{job_id}").status_code, 404)
        self.assertEqual(self.client.get("/api/history/..%2Fx").status_code in (400, 404), True)

    def test_encode_runs_are_in_history(self):
        records = self.client.get("/api/history?kind=encode").json()["records"]
        self.assertTrue(records)
        self.assertTrue(any(o["name"].endswith(".npy") for o in records[0]["outputs"]))

    def test_queue_endpoint_shape(self):
        snap = self.client.get("/api/queue").json()
        self.assertIn("running", snap)
        self.assertIsInstance(snap["queued"], list)

    def test_library_molecules_default_and_filtered_pagination(self):
        # Default call (no query params) returns all rows and total metadata.
        full = self.client.get(f"/api/libraries/{self.stem}/molecules").json()
        self.assertEqual(full["library"], self.stem)
        self.assertEqual(full["total"], len(LIBRARY) + 1)
        self.assertEqual(len(full["molecules"]), len(LIBRARY) + 1)
        self.assertTrue(full["molecules"][0]["ok"])
        self.assertFalse(full["molecules"][-1]["ok"])

        # Pagination with offset and limit.
        page = self.client.get(f"/api/libraries/{self.stem}/molecules", params={"offset": 2, "limit": 3}).json()
        self.assertEqual(page["total"], len(LIBRARY) + 1)
        self.assertEqual(page["offset"], 2)
        self.assertEqual(page["limit"], 3)
        self.assertEqual([m["index"] for m in page["molecules"]], [2, 3, 4])

        # Case-insensitive filter by name with pagination.
        filtered = self.client.get(
            f"/api/libraries/{self.stem}/molecules",
            params={"q": "zepam", "offset": 1, "limit": 1},
        ).json()
        self.assertEqual(filtered["total"], 3)
        self.assertEqual(len(filtered["molecules"]), 1)
        self.assertEqual(filtered["molecules"][0]["name"], "Lorazepam")

        # Empty match returns empty list and total=0.
        empty = self.client.get(f"/api/libraries/{self.stem}/molecules", params={"q": "no-such-mol"}).json()
        self.assertEqual(empty["total"], 0)
        self.assertEqual(empty["molecules"], [])

    def test_scaffold_accepts_valid_types_and_confines_output(self):
        smiles = [s for _, s in LIBRARY[:6]]
        names = [n for n, _ in LIBRARY[:6]]
        outputs_root = self.server.OUTPUTS_DIR.resolve()
        for scaffold_type in ("generic", "murcko"):
            resp = self.client.post("/api/scaffold", json={
                "smiles": smiles,
                "names": names,
                "scaffold_type": scaffold_type,
                "split_mode": "kfold",
                "n_splits": 3,
            })
            self.assertEqual(resp.status_code, 200, resp.text)
            data = resp.json()
            self.assertEqual(data["total_molecules"], len(smiles))
            self.assertTrue(data["output_csv_name"].startswith(f"scaffold_{scaffold_type}_"))
            self.assertTrue(data["output_csv_name"].endswith(".csv"))
            out_path = (self.server.OUTPUTS_DIR / data["output_csv_name"]).resolve()
            self.assertTrue(out_path.is_relative_to(outputs_root))
            self.assertTrue(out_path.is_file())

    def test_scaffold_rejects_invalid_scaffold_type(self):
        smiles = [s for _, s in LIBRARY[:6]]
        before_files = set(self.tmp.rglob("*"))
        invalid_types = [
            "../pwn",
            "..\\pwn",
            "a/b",
            "generic/../evil",
            "unknown",
            "GENERIC",
            " generic ",
            "",
        ]
        for bad_type in invalid_types:
            resp = self.client.post("/api/scaffold", json={
                "smiles": smiles,
                "scaffold_type": bad_type,
                "split_mode": "kfold",
                "n_splits": 3,
            })
            self.assertIn(resp.status_code, (400, 422), f"expected 400/422 for {bad_type!r}, got {resp.status_code}")
        self.assertEqual(set(self.tmp.rglob("*")), before_files)

    def test_scaffold_defensive_handler_rejects_invalid_type(self):
        from fastapi import HTTPException

        before_files = set(self.tmp.rglob("*"))
        unvalidated = self.server.ScaffoldRequest.model_construct(
            smiles=[s for _, s in LIBRARY[:6]],
            names=None,
            scaffold_type="../escape",
            split_mode="kfold",
            n_splits=3,
            test_size=0.2,
        )
        with self.assertRaises(HTTPException) as ctx:
            self.server.split_scaffolds(unvalidated)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(set(self.tmp.rglob("*")), before_files)


class LibraryMoleculeFilterTests(unittest.TestCase):
    """Dependency-free tests for the /api/libraries/{stem}/molecules filter/slice logic."""

    def setUp(self):
        from app import similarity as sim

        self.sim = sim
        self.names = [n for n, _ in LIBRARY] + ["Broken"]
        self.smiles = [s for _, s in LIBRARY] + ["not_a_smiles"]
        self.valid_idx = list(range(len(LIBRARY)))

    def test_default_returns_all_molecules(self):
        page, total = self.sim.filter_library_molecules(self.names, self.smiles, self.valid_idx)
        self.assertEqual(total, len(LIBRARY) + 1)
        self.assertEqual(len(page), len(LIBRARY) + 1)
        self.assertEqual(page[0]["name"], "Aspirin")
        self.assertTrue(page[0]["ok"])
        self.assertFalse(page[-1]["ok"])

    def test_offset_and_limit_slice(self):
        page, total = self.sim.filter_library_molecules(
            self.names, self.smiles, self.valid_idx, offset=3, limit=2
        )
        self.assertEqual(total, len(LIBRARY) + 1)
        self.assertEqual([m["name"] for m in page], ["Ibuprofen", "Naproxen"])
        self.assertEqual([m["index"] for m in page], [3, 4])

        past_end, total2 = self.sim.filter_library_molecules(
            self.names, self.smiles, self.valid_idx, offset=999, limit=10
        )
        self.assertEqual(total2, len(LIBRARY) + 1)
        self.assertEqual(past_end, [])

    def test_query_matches_name_smiles_and_index(self):
        by_name, total = self.sim.filter_library_molecules(
            self.names, self.smiles, self.valid_idx, q="ZEPAM", offset=1, limit=2
        )
        self.assertEqual(total, 3)
        self.assertEqual([m["name"] for m in by_name], ["Lorazepam", "Nordazepam"])

        by_smiles, smi_total = self.sim.filter_library_molecules(
            self.names, self.smiles, self.valid_idx, q="Cn1cnc2"
        )
        self.assertEqual(smi_total, 2)
        self.assertEqual({m["name"] for m in by_smiles}, {"Caffeine", "Theobromine"})

        by_idx, idx_total = self.sim.filter_library_molecules(
            self.names, self.smiles, self.valid_idx, q="#1"
        )
        self.assertEqual(idx_total, 1)
        self.assertEqual(by_idx[0]["name"], "Aspirin")

        empty, empty_total = self.sim.filter_library_molecules(
            self.names, self.smiles, self.valid_idx, q="nonexistent"
        )
        self.assertEqual(empty_total, 0)
        self.assertEqual(empty, [])


if __name__ == "__main__":
    unittest.main()
