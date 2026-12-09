"""Signed model checkpoint persistence for ZAO Molecular Workbench.

``joblib.load`` executes arbitrary pickle bytecode during deserialization. To
prevent untrusted or tampered ``.joblib`` checkpoints from executing code when
loaded by ``app/server.py`` or ``app/wsl_worker.py``, every locally trained
model is authenticated with an HMAC-SHA256 digest stored in a ``.sig`` sidecar
file (``<model>.joblib.sig``) and verified in constant time *before*
``joblib.load`` is called.

The signing key lives in a workspace-local file (``.zao_model_signing.key`` at
the repository root, outside ``models/`` so it cannot be served by
``/api/download/models/{filename}``) with user-only (``0o600``) permissions on
POSIX systems. Because the file is workspace-local, both the Windows server and
the WSL2 worker read the exact same key automatically.

This module uses only the Python standard library at import time (``joblib`` is
imported lazily) so it can be unit-tested in dependency-free CI environments.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import secrets
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KEY_PATH = WORKSPACE_DIR / ".zao_model_signing.key"
SIGNING_KEY_ENV = "ZAO_MODEL_SIGNING_KEY_PATH"

_KEY_BYTES = 32
_HEX_DIGEST_LEN = 64
_HEX_CHARS = frozenset("0123456789abcdef")
_CHUNK_SIZE = 64 * 1024


class ModelIntegrityError(ValueError):
    """Raised when a model checkpoint is unsigned, malformed, or tampered."""


def resolve_key_path(key_path: Path | str | None = None) -> Path:
    """Return the signing key path, honoring an explicit argument or env var."""
    if key_path is not None:
        return Path(key_path)
    env_override = os.environ.get(SIGNING_KEY_ENV, "").strip()
    if env_override:
        return Path(env_override)
    return DEFAULT_KEY_PATH


def signature_path_for(model_path: Path | str) -> Path:
    """Return the ``.sig`` sidecar path for ``model_path`` (e.g. ``foo.joblib.sig``)."""
    path = Path(model_path)
    return path.with_suffix(path.suffix + ".sig")


def _parse_key_bytes(raw: str, path: Path) -> bytes:
    cleaned = raw.strip().lower()
    try:
        key = bytes.fromhex(cleaned)
    except ValueError as exc:
        raise ModelIntegrityError(f"Signing key file {path} is not valid hex") from exc
    if len(key) < _KEY_BYTES:
        raise ModelIntegrityError(f"Signing key file {path} is too short (expected at least {_KEY_BYTES} bytes)")
    return key


def load_or_create_signing_key(key_path: Path | str | None = None, *, create: bool = True) -> bytes:
    """Read the per-installation HMAC key, creating it with ``0o600`` mode if needed."""
    path = resolve_key_path(key_path)
    if path.is_file():
        return _parse_key_bytes(path.read_text(encoding="utf-8"), path)

    if not create:
        raise ModelIntegrityError(
            f"Model signing key not found at {path}. Refusing to load unverified checkpoint."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(_KEY_BYTES)
    payload = (key.hex() + "\n").encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        return _parse_key_bytes(path.read_text(encoding="utf-8"), path)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)

    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return key


def compute_file_hmac(model_path: Path | str, key: bytes) -> str:
    """Compute the lowercase HMAC-SHA256 hex digest of ``model_path``."""
    path = Path(model_path)
    mac = hmac.new(key, digestmod=hashlib.sha256)
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            mac.update(chunk)
    return mac.hexdigest()


def _read_expected_digest(sig_path: Path, model_path: Path) -> str:
    if not sig_path.is_file():
        raise ModelIntegrityError(
            f"Refusing to load unsigned model checkpoint '{model_path.name}' "
            f"(missing signature sidecar '{sig_path.name}'). "
            f"Untrusted external .joblib files are blocked to prevent arbitrary code execution. "
            f"If you trained this model locally before signing was enabled, re-sign it with: "
            f"python -m app.model_io sign \"{model_path}\""
        )
    try:
        raw = sig_path.read_text(encoding="utf-8").strip().lower()
    except (OSError, UnicodeDecodeError) as exc:
        raise ModelIntegrityError(
            f"Refusing to load model checkpoint '{model_path.name}': "
            f"signature file '{sig_path.name}' could not be read."
        ) from exc

    if len(raw) != _HEX_DIGEST_LEN or any(ch not in _HEX_CHARS for ch in raw):
        raise ModelIntegrityError(
            f"Refusing to load model checkpoint '{model_path.name}': "
            f"signature file '{sig_path.name}' is malformed."
        )
    return raw


def sign_model_file(model_path: Path | str, *, key_path: Path | str | None = None) -> str:
    """Sign an existing ``.joblib`` checkpoint and write its ``.sig`` sidecar."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    key = load_or_create_signing_key(key_path, create=True)
    digest = compute_file_hmac(path, key)
    sig_path = signature_path_for(path)
    sig_path.write_text(digest + "\n", encoding="utf-8")
    return digest


def verify_model_signature(model_path: Path | str, *, key_path: Path | str | None = None) -> None:
    """Verify a model checkpoint's HMAC-SHA256 sidecar in constant time.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
        ModelIntegrityError: If the signature or key is missing, malformed, or
            does not match the file contents.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    sig_path = signature_path_for(path)
    expected = _read_expected_digest(sig_path, path)
    key = load_or_create_signing_key(key_path, create=False)
    actual = compute_file_hmac(path, key)
    if not hmac.compare_digest(actual, expected):
        raise ModelIntegrityError(
            f"Refusing to load model checkpoint '{path.name}': "
            f"HMAC-SHA256 signature verification failed (file may be tampered or from an untrusted source)."
        )


def _get_joblib():
    import joblib

    return joblib


def save_signed_model(
    model: Any,
    model_path: Path | str,
    *,
    key_path: Path | str | None = None,
    dumper: Callable[[Any, Path], Any] | None = None,
) -> str:
    """Serialize ``model`` to ``model_path`` and write its HMAC-SHA256 sidecar."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_fn = dumper if dumper is not None else _get_joblib().dump
    dump_fn(model, path)
    return sign_model_file(path, key_path=key_path)


def load_verified_model(
    model_path: Path | str,
    *,
    key_path: Path | str | None = None,
    loader: Callable[[Path], Any] | None = None,
) -> Any:
    """Verify ``model_path``'s HMAC-SHA256 signature and then deserialize it."""
    path = Path(model_path)
    verify_model_signature(path, key_path=key_path)
    load_fn = loader if loader is not None else _get_joblib().load
    return load_fn(path)


def _iter_model_targets(paths: list[Path]) -> list[Path]:
    targets: list[Path] = []
    for item in paths:
        if item.is_dir():
            targets.extend(sorted(p for p in item.glob("*.joblib") if not p.name.startswith("._")))
        else:
            targets.append(item)
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.model_io",
        description="Sign or verify local ZAO .joblib model checkpoints.",
    )
    parser.add_argument(
        "--key-path",
        type=Path,
        default=None,
        help=f"Override signing key path (default: {DEFAULT_KEY_PATH})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sign_p = sub.add_parser("sign", help="Sign trusted local .joblib model file(s) or a models directory.")
    sign_p.add_argument("paths", nargs="+", type=Path, help="Model .joblib file(s) or directory")

    verify_p = sub.add_parser("verify", help="Verify HMAC-SHA256 signature(s) without loading the model.")
    verify_p.add_argument("paths", nargs="+", type=Path, help="Model .joblib file(s) or directory")

    args = parser.parse_args(argv)
    targets = _iter_model_targets(args.paths)
    if not targets:
        print("No .joblib model files found.", file=sys.stderr)
        return 1

    exit_code = 0
    for target in targets:
        try:
            if args.command == "sign":
                digest = sign_model_file(target, key_path=args.key_path)
                print(f"[SIGNED] {target} ({digest[:16]}...)")
            else:
                verify_model_signature(target, key_path=args.key_path)
                print(f"[OK] {target}")
        except (FileNotFoundError, ModelIntegrityError) as exc:
            print(f"[FAIL] {target}: {exc}", file=sys.stderr)
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
