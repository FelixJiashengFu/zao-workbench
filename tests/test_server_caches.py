"""Dependency-free unit tests for backend TTL and mtime caches in app/server.py."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _import_server_with_stubs() -> tuple[types.ModuleType, dict[str, object | None], object | None, bool]:
    """Import ``app.server`` even in bare-Python CI without torch/rdkit/fastapi."""
    saved_server = sys.modules.get("app.server")
    if saved_server is not None:
        return saved_server, {}, saved_server, False

    saved_modules: dict[str, object | None] = {}
    injected_any = False

    def _is_installed(root_pkg: str) -> bool:
        return root_pkg in sys.modules or importlib.util.find_spec(root_pkg) is not None

    def _ensure_mod(name: str, attrs: dict | None = None) -> types.ModuleType:
        nonlocal injected_any
        if name in sys.modules:
            return sys.modules[name]
        if name not in saved_modules:
            saved_modules[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        injected_any = True
        return mod

    # Stub heavy optional dependencies only when genuinely absent.
    if not _is_installed("joblib"):
        _ensure_mod("joblib", {"load": lambda *a, **kw: None, "dump": lambda *a, **kw: None})
    if not _is_installed("numpy"):
        _ensure_mod("numpy", {"ndarray": object, "floating": float, "nan": float("nan")})

    if not _is_installed("torch"):
        torch_cuda = types.SimpleNamespace(
            is_available=lambda: False,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
            empty_cache=lambda: None,
        )
        torch_mps = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        _ensure_mod(
            "torch",
            {
                "__version__": "0.0.0-stub",
                "Tensor": type("Tensor", (), {}),
                "version": types.SimpleNamespace(cuda=None),
                "cuda": torch_cuda,
                "mps": torch_mps,
                "backends": types.SimpleNamespace(mps=torch_mps),
            },
        )

    if not _is_installed("zao"):
        _ensure_mod(
            "zao",
            {
                "__version__": "0.0.0-stub",
                "ZAOClassifier": object,
                "ZAORegressor": object,
                "ZAOTransformer": object,
                "scaffold_groups": lambda smiles, **kw: list(range(len(smiles))),
            },
        )
        _ensure_mod("zao.predictors")
        _ensure_mod("zao.predictors.estimator", {"default_features": lambda *a, **kw: []})
        _ensure_mod("zao.preprocess")
        _ensure_mod("zao.preprocess.standardize", {"standardize_smiles": lambda s: s})

    if not _is_installed("rdkit"):
        chem = _ensure_mod("rdkit.Chem", {"MolFromSmiles": lambda s: None})
        _ensure_mod("rdkit.Chem.AllChem")
        _ensure_mod("rdkit.Chem.Descriptors")
        _ensure_mod("rdkit.Chem.rdMolDescriptors")
        draw = _ensure_mod("rdkit.Chem.Draw", {"rdMolDraw2D": types.SimpleNamespace()})
        chem.AllChem = sys.modules["rdkit.Chem.AllChem"]
        chem.Descriptors = sys.modules["rdkit.Chem.Descriptors"]
        chem.rdMolDescriptors = sys.modules["rdkit.Chem.rdMolDescriptors"]
        chem.Draw = draw
        _ensure_mod("rdkit", {"Chem": chem})

    if not _is_installed("sklearn"):
        _ensure_mod("sklearn")
        _ensure_mod(
            "sklearn.metrics",
            {
                "accuracy_score": lambda *a, **kw: 0.0,
                "f1_score": lambda *a, **kw: 0.0,
                "mean_absolute_error": lambda *a, **kw: 0.0,
                "r2_score": lambda *a, **kw: 0.0,
                "root_mean_squared_error": lambda *a, **kw: 0.0,
            },
        )
        _ensure_mod(
            "sklearn.model_selection",
            {"GroupKFold": object, "GroupShuffleSplit": object},
        )

    if not _is_installed("fastapi"):
        class _DummyFastAPI:
            def __init__(self, *a, **kw):
                self.routes = {}

            def add_middleware(self, *a, **kw):
                pass

            def mount(self, *a, **kw):
                pass

            def _route(self, method: str, path: str):
                def dec(fn):
                    self.routes[(method, path)] = fn
                    return fn

                return dec

            def get(self, path: str, **kw):
                return self._route("GET", path)

            def post(self, path: str, **kw):
                return self._route("POST", path)

            def delete(self, path: str, **kw):
                return self._route("DELETE", path)

        _ensure_mod(
            "fastapi",
            {
                "FastAPI": _DummyFastAPI,
                "File": lambda *a, **kw: None,
                "HTTPException": Exception,
                "Request": object,
                "UploadFile": object,
            },
        )
        _ensure_mod("fastapi.responses", {"FileResponse": object, "HTMLResponse": object})
        _ensure_mod("fastapi.staticfiles", {"StaticFiles": lambda *a, **kw: None})

    if not _is_installed("pydantic"):
        class _DummyBaseModel:
            def __init__(self, **kw):
                self.__dict__.update(kw)

            def model_dump(self):
                return dict(self.__dict__)

        _ensure_mod("pydantic", {"BaseModel": _DummyBaseModel, "Field": lambda *a, **kw: None})

    return importlib.import_module("app.server"), saved_modules, saved_server, injected_any


class ServerCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.server,
            cls._saved_modules,
            cls._saved_server,
            cls._injected,
        ) = _import_server_with_stubs()

    @classmethod
    def tearDownClass(cls):
        if cls._injected:
            if cls._saved_server is None:
                sys.modules.pop("app.server", None)
            else:
                sys.modules["app.server"] = cls._saved_server
            for name, orig in cls._saved_modules.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

    def setUp(self):
        self.server._system_probe_cache.invalidate()
        with self.server._recent_files_cache_lock:
            self.server._recent_files_cache.clear()
        with self.server._saved_models_cache_lock:
            self.server._saved_models_cache.clear()
            self.server._model_meta_cache.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.server._system_probe_cache.invalidate()
        with self.server._recent_files_cache_lock:
            self.server._recent_files_cache.clear()
        with self.server._saved_models_cache_lock:
            self.server._saved_models_cache.clear()
            self.server._model_meta_cache.clear()
        self.tmp.cleanup()

    def test_get_gpu_info_uses_5s_ttl_and_unload_invalidates(self):
        fake_out = "RTX 4090, 1024, 24576, 23552, 42, 5, 550.00\n"
        with mock.patch.object(self.server.subprocess, "check_output", return_value=fake_out) as spy:
            first = self.server.get_gpu_info()
            second = self.server.get_gpu_info()
            self.assertEqual(spy.call_count, 1)
            self.assertTrue(first["available"])
            self.assertEqual(second["name"], "RTX 4090")

            # Explicit unload must bypass/invalidate the GPU cache.
            with mock.patch.object(self.server, "unload_windows_model", return_value=False):
                res = self.server.unload_gpu()
            self.assertTrue(res["ok"])
            self.assertEqual(spy.call_count, 2)

    def test_check_hf_weights_cached_uses_60s_ttl(self):
        hub_root = self.tmp_path / "hf_hub"
        weights_dir = hub_root / "models--syntheticgestalt--zao" / "snapshots" / "abc"
        weights_dir.mkdir(parents=True)
        (weights_dir / "model.safetensors").write_bytes(b"weights")

        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_root)}, clear=False):
            with mock.patch.object(Path, "rglob", autospec=True, wraps=Path.rglob) as spy:
                self.assertTrue(self.server.check_hf_weights_cached())
                self.assertTrue(self.server.check_hf_weights_cached())
                self.assertEqual(spy.call_count, 1)

    def test_egmof_environment_cache_invalidates_on_config_save(self):
        with mock.patch.object(self.server, "WORKSPACE_DIR", self.tmp_path):
            with mock.patch.object(
                self.server,
                "detect_egmof_environment",
                wraps=self.server.detect_egmof_environment,
            ) as spy:
                env1 = self.server.get_egmof_environment(probe_binary=False)
                env2 = self.server.get_egmof_environment(probe_binary=False)
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(env1["binary_found"], env2["binary_found"])

                self.server.save_egmof_config(self.tmp_path, {"egmof_rs_bin": "", "models_dir": "", "egmof_repo_dir": "", "egmof_python_bin": ""})
                self.server.invalidate_egmof_environment_cache()
                self.server.get_egmof_environment(probe_binary=False)
                self.assertEqual(spy.call_count, 2)

    def test_list_recent_files_caches_until_folder_changes(self):
        out_dir = self.tmp_path / "outputs"
        out_dir.mkdir()
        (out_dir / "a.csv").write_text("x\n", encoding="utf-8")

        first = self.server.list_recent_files(out_dir)
        self.assertEqual([f["name"] for f in first], ["a.csv"])
        with mock.patch.object(self.server.time, "strftime", wraps=self.server.time.strftime) as spy:
            second = self.server.list_recent_files(out_dir)
            self.assertEqual(spy.call_count, 0)
            self.assertEqual(second, first)

            (out_dir / "b.csv").write_text("y\n", encoding="utf-8")
            third = self.server.list_recent_files(out_dir)
            self.assertEqual(spy.call_count, 2)
            self.assertEqual({f["name"] for f in third}, {"a.csv", "b.csv"})

    def test_list_saved_models_does_not_reparse_unchanged_meta_json(self):
        models_dir = self.tmp_path / "models"
        models_dir.mkdir()
        (models_dir / "m1.joblib").write_bytes(b"m1")
        (models_dir / "m1.meta.json").write_text(
            json.dumps({"engine": "windows", "task_type": "regression", "n_samples": 10}),
            encoding="utf-8",
        )

        with mock.patch.object(self.server, "MODELS_DIR", models_dir):
            with mock.patch.object(self.server.json, "loads", wraps=self.server.json.loads) as spy:
                first = self.server.list_saved_models()
                second = self.server.list_saved_models()
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(first[0]["name"], "m1")
                self.assertEqual(second, first)

                # Adding a second model should parse only m2.meta.json, not m1.meta.json again.
                (models_dir / "m2.joblib").write_bytes(b"m2")
                (models_dir / "m2.meta.json").write_text(
                    json.dumps({"engine": "wsl2", "task_type": "classification", "n_samples": 20}),
                    encoding="utf-8",
                )
                third = self.server.list_saved_models()
                self.assertEqual(spy.call_count, 2)
                self.assertEqual({m["name"] for m in third}, {"m1", "m2"})


if __name__ == "__main__":
    unittest.main()
