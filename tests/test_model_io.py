"""Unit tests for signed model I/O (app/model_io.py) and restricted pickle loading."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import pickle
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import model_io  # noqa: E402


def _load_catalog_module():
    spec = importlib.util.spec_from_file_location(
        "build_egmof_bb_catalog", ROOT / "scripts" / "build_egmof_bb_catalog.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_dump(obj, path: Path) -> None:
    path.write_bytes(json.dumps(obj, sort_keys=True).encode("utf-8"))


def _stub_load(path: Path):
    return json.loads(path.read_bytes().decode("utf-8"))


_PROBE_CALLED = False


def _evil_probe(marker: str) -> str:
    global _PROBE_CALLED
    _PROBE_CALLED = True
    return marker


class _ExploitPayload:
    def __reduce__(self):
        return (_evil_probe, ("pwned",))


class _OsSystemPayload:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


class ModelIoSigningTests(unittest.TestCase):
    def test_save_and_load_verified_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_path = root / ".signing.key"
            model_path = root / "models" / "demo.joblib"
            payload = {"estimator": "ZAORegressor", "weights": [1, 2, 3]}

            digest = model_io.save_signed_model(payload, model_path, key_path=key_path, dumper=_stub_dump)
            self.assertEqual(len(digest), 64)
            self.assertTrue(model_path.is_file())
            self.assertTrue(model_io.signature_path_for(model_path).is_file())
            self.assertTrue(key_path.is_file())

            if os.name != "nt":
                mode = stat.S_IMODE(key_path.stat().st_mode)
                self.assertEqual(mode, 0o600, f"expected 0o600 key permissions, got {oct(mode)}")

            loaded = model_io.load_verified_model(model_path, key_path=key_path, loader=_stub_load)
            self.assertEqual(loaded, payload)

    def test_tampered_model_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_path = root / ".signing.key"
            model_path = root / "demo.joblib"
            model_io.save_signed_model({"ok": True}, model_path, key_path=key_path, dumper=_stub_dump)

            # Flip a byte in the saved checkpoint.
            data = bytearray(model_path.read_bytes())
            data[-1] ^= 0x01
            model_path.write_bytes(bytes(data))

            loader_called = False

            def spy_loader(path: Path):
                nonlocal loader_called
                loader_called = True
                return _stub_load(path)

            with self.assertRaises(model_io.ModelIntegrityError) as ctx:
                model_io.load_verified_model(model_path, key_path=key_path, loader=spy_loader)

            self.assertFalse(loader_called, "loader must never be called for a tampered checkpoint")
            self.assertIn("signature verification failed", str(ctx.exception))

    def test_missing_signature_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_path = root / ".signing.key"
            model_path = root / "untrusted.joblib"
            _stub_dump({"from": "internet"}, model_path)

            loader_called = False

            def spy_loader(path: Path):
                nonlocal loader_called
                loader_called = True
                return _stub_load(path)

            with self.assertRaises(model_io.ModelIntegrityError) as ctx:
                model_io.load_verified_model(model_path, key_path=key_path, loader=spy_loader)

            self.assertFalse(loader_called, "loader must never be called for an unsigned checkpoint")
            self.assertIn("unsigned model checkpoint", str(ctx.exception))
            self.assertIn("python -m app.model_io sign", str(ctx.exception))

    def test_malformed_signature_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_path = root / ".signing.key"
            model_path = root / "demo.joblib"
            model_io.save_signed_model({"ok": True}, model_path, key_path=key_path, dumper=_stub_dump)

            sig_path = model_io.signature_path_for(model_path)
            for bad_content in (b"", b"not-hex\n", b"a" * 63, b"\xff\xfe\xfd"):
                sig_path.write_bytes(bad_content)
                loader_called = False

                def spy_loader(path: Path):
                    nonlocal loader_called
                    loader_called = True
                    return _stub_load(path)

                with self.assertRaises(model_io.ModelIntegrityError):
                    model_io.load_verified_model(model_path, key_path=key_path, loader=spy_loader)
                self.assertFalse(loader_called)

    def test_different_key_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_a = root / "key_a"
            key_b = root / "key_b"
            model_path = root / "demo.joblib"

            model_io.save_signed_model({"ok": True}, model_path, key_path=key_a, dumper=_stub_dump)
            model_io.load_or_create_signing_key(key_b, create=True)

            loader_called = False

            def spy_loader(path: Path):
                nonlocal loader_called
                loader_called = True
                return _stub_load(path)

            with self.assertRaises(model_io.ModelIntegrityError):
                model_io.load_verified_model(model_path, key_path=key_b, loader=spy_loader)
            self.assertFalse(loader_called)

    def test_missing_key_on_load_fails_without_creating_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_path = root / "missing.key"
            model_path = root / "demo.joblib"
            _stub_dump({"ok": True}, model_path)
            model_io.signature_path_for(model_path).write_text("0" * 64 + "\n", encoding="utf-8")

            with self.assertRaises(model_io.ModelIntegrityError):
                model_io.load_verified_model(model_path, key_path=key_path, loader=_stub_load)
            self.assertFalse(key_path.exists())

    def test_env_key_override_and_cli_resign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_path = root / "env.key"
            models_dir = root / "models"
            models_dir.mkdir()
            legacy_model = models_dir / "legacy.joblib"
            apple_double = models_dir / "._legacy.joblib"
            _stub_dump({"legacy": 42}, legacy_model)
            apple_double.write_bytes(b"resource-fork")

            with mock.patch.dict(os.environ, {model_io.SIGNING_KEY_ENV: str(key_path)}):
                self.assertEqual(model_io.resolve_key_path(), key_path)
                # Unsigned fails CLI verify.
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    self.assertEqual(model_io.main(["verify", str(models_dir)]), 1)
                self.assertIn("[FAIL]", err_buf.getvalue())
                # CLI sign signs legacy.joblib and ignores AppleDouble ._legacy.joblib.
                out_buf = io.StringIO()
                with contextlib.redirect_stdout(out_buf):
                    self.assertEqual(model_io.main(["sign", str(models_dir)]), 0)
                self.assertIn("[SIGNED]", out_buf.getvalue())
                self.assertFalse(model_io.signature_path_for(apple_double).exists())
                # Now verify and load succeed.
                ok_buf = io.StringIO()
                with contextlib.redirect_stdout(ok_buf):
                    self.assertEqual(model_io.main(["verify", str(models_dir)]), 0)
                self.assertIn("[OK]", ok_buf.getvalue())
                loaded = model_io.load_verified_model(legacy_model, loader=_stub_load)
                self.assertEqual(loaded, {"legacy": 42})

    def test_default_key_path_is_outside_downloadable_dirs(self):
        models_dir = (ROOT / "models").resolve()
        outputs_dir = (ROOT / "outputs").resolve()
        key_path = model_io.DEFAULT_KEY_PATH.resolve()
        self.assertFalse(key_path.is_relative_to(models_dir))
        self.assertFalse(key_path.is_relative_to(outputs_dir))


class RestrictedCatalogUnpicklerTests(unittest.TestCase):
    def setUp(self):
        self.catalog = _load_catalog_module()

    def test_prefers_json_over_pkl(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "bb2selfies.json").write_text(
                json.dumps({"bb_json": "[Lr][C][Lr]"}), encoding="utf-8"
            )
            # Even if a malicious pickle is present alongside JSON, JSON wins and pickle is untouched.
            with (data_dir / "bb2selfies.pkl").open("wb") as fh:
                pickle.dump(_ExploitPayload(), fh)

            result = self.catalog.load_bb2selfies(data_dir)
            self.assertEqual(result, {"bb_json": "[Lr][C][Lr]"})

    def test_restricted_pkl_loads_plain_str_dict_across_protocols(self):
        expected = {"e0": "[Lr][C][=C][Lr]", "n1": "[Lr][C][C][Lr]"}
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                with (data_dir / "bb2selfies.pkl").open("wb") as fh:
                    pickle.dump(expected, fh, protocol=proto)
                result = self.catalog.load_bb2selfies(data_dir)
                self.assertEqual(result, expected, f"failed for pickle protocol {proto}")

    def test_restricted_pkl_blocks_global_callables_before_execution(self):
        global _PROBE_CALLED
        _PROBE_CALLED = False

        for payload in (_ExploitPayload(), _OsSystemPayload()):
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                with (data_dir / "bb2selfies.pkl").open("wb") as fh:
                    pickle.dump(payload, fh)

                with self.assertRaises(pickle.UnpicklingError):
                    self.catalog.load_bb2selfies(data_dir)

        self.assertFalse(_PROBE_CALLED, "restricted unpickler executed a global callable")

    def test_rejects_non_string_mapping_or_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                self.catalog.load_bb2selfies(data_dir)

            (data_dir / "bb2selfies.json").write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.catalog.load_bb2selfies(data_dir)

            (data_dir / "bb2selfies.json").write_text(json.dumps({"bb": 123}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.catalog.load_bb2selfies(data_dir)


class StaticWiringTests(unittest.TestCase):
    def test_server_and_wsl_worker_use_signed_model_io(self):
        for rel_path in ("app/server.py", "app/wsl_worker.py"):
            text = (ROOT / rel_path).read_text(encoding="utf-8")
            self.assertIn("save_signed_model(", text, rel_path)
            self.assertIn("load_verified_model(", text, rel_path)
            self.assertNotIn("joblib.dump(", text, rel_path)
            self.assertNotIn("joblib.load(", text, rel_path)

    def test_catalog_builder_has_no_unrestricted_pickle_load(self):
        text = (ROOT / "scripts" / "build_egmof_bb_catalog.py").read_text(encoding="utf-8")
        self.assertNotIn("pickle.load(", text)
        self.assertIn("_RestrictedDictUnpickler", text)
        self.assertIn("bb2selfies.json", text)


if __name__ == "__main__":
    unittest.main()
