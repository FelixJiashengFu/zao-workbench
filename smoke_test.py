"""Cross-platform smoke test for the ZAO workbench dependencies.

Encodes three molecules into 2,048-dimensional embeddings on whatever
accelerator this machine actually has, in priority order:

    NVIDIA CUDA (Windows / Linux) -> Apple MPS (macOS) -> CPU

This mirrors ``app.server._pick_local_device`` so the self-check behaves the
same way as the desktop app on Windows, macOS and Linux.

Usage::

    python smoke_test.py                 # auto-detect the device
    python smoke_test.py --device cpu   # force a specific device
"""

from __future__ import annotations

import argparse
import time
from typing import Any


def pick_device(torch_module: Any, requested: str = "auto") -> str:
    """Resolve ``--device`` to a usable backend.

    ``torch_module`` is passed in explicitly so this function can be unit
    tested with a stub, without importing PyTorch (or ZAO) at all.
    """
    cuda_available = bool(torch_module.cuda.is_available())
    mps_backend = getattr(torch_module.backends, "mps", None)
    mps_available = bool(
        mps_backend is not None
        and getattr(mps_backend, "is_available", lambda: False)()
    )

    if requested == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"

    if requested == "cuda" and not cuda_available:
        raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
    if requested == "mps" and not mps_available:
        raise RuntimeError("--device mps requested, but torch.backends.mps.is_available() is False")
    return requested


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Inference device (default: auto = CUDA -> MPS -> CPU)",
    )
    args = parser.parse_args()

    # Heavy imports stay inside main(): the module itself remains importable
    # for dependency-free unit tests and static checks.
    import numpy as np
    import torch
    import zao
    from zao import ZAOTransformer, scaffold_groups

    device = pick_device(torch, args.device)
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(
        mps_backend is not None
        and getattr(mps_backend, "is_available", lambda: False)()
    )

    print(f"torch: {torch.__version__} (CUDA build: {torch.version.cuda})")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Apple MPS available: {mps_available}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, CC: {torch.cuda.get_device_capability(0)}")
        torch.cuda.reset_peak_memory_stats()
    print(f"Selected device: {device}")
    print(f"zao: {zao.__version__}")

    # nvMolKit is a Windows/WSL2-only optional backend; its absence is normal
    # on macOS and must not break the self-check.
    try:
        from zao.preprocess.conformers import gpu_available

        gpu_status: Any = gpu_available()
    except Exception as exc:  # noqa: BLE001 - report, never fail the smoke test
        gpu_status = f"unavailable ({type(exc).__name__}: {exc})"
    print(f"nvMolKit GPU conformers available: {gpu_status}")

    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",       # Aspirin
        "c1ccc2[nH]ccc2c1",            # Indole
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # Caffeine
    ]

    t0 = time.perf_counter()
    transformer = ZAOTransformer(
        device=device,
        conformer_backend="cpu",
        batch_size=16,
        chunk_size=500,
        n_jobs=4,
    )
    X = transformer.transform(smiles)
    elapsed = time.perf_counter() - t0

    assert X.shape == (3, 2048), f"Unexpected shape: {X.shape}"
    assert not np.isnan(X).any(), "Embeddings contain NaN"
    assert np.isfinite(X).all(), "Embeddings contain non-finite values"

    norms = np.linalg.norm(X, axis=1)
    peak_vram_mib = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    groups = scaffold_groups(smiles)

    print(f"Embedding shape: {X.shape}, dtype: {X.dtype}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"L2 norms: {norms.tolist()}")
    print(f"Peak CUDA memory allocated: {peak_vram_mib:.1f} MiB")
    print(f"Scaffold groups: {groups}")
    print(f"Smoke test passed on device: {device}")


if __name__ == "__main__":
    main()
