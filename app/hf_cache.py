"""Locate the ZAO checkpoint cache without importing Hugging Face or PyTorch."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def resolve_hf_hub_dir(home: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    hub = source.get("HF_HUB_CACHE") or source.get("HUGGINGFACE_HUB_CACHE")
    if hub:
        hub_root = Path(os.path.expandvars(hub)).expanduser()
    else:
        cache_home = source.get("XDG_CACHE_HOME") or str((home or Path.home()) / ".cache")
        hf_home = source.get("HF_HOME") or str(Path(cache_home) / "huggingface")
        hub_root = Path(os.path.expandvars(hf_home)).expanduser() / "hub"
    return hub_root / "models--syntheticgestalt--zao"


def check_weights(hub_dir: Path) -> bool:
    """Report a checkpoint file's presence, including valid cache symlinks."""
    try:
        return hub_dir.is_dir() and any(path.is_file() for path in hub_dir.rglob("model.safetensors"))
    except OSError:
        return False
