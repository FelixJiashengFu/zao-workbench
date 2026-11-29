import time
import numpy as np
import torch
import zao
from zao import ZAOTransformer, scaffold_groups
from zao.preprocess.conformers import gpu_available


def main():
    print(f"torch: {torch.__version__} (CUDA: {torch.version.cuda})")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}, CC: {torch.cuda.get_device_capability(0)}")
        torch.cuda.reset_peak_memory_stats()
    print(f"zao: {zao.__version__}")
    print(f"nvMolKit GPU conformers available: {gpu_available()}")

    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",       # Aspirin
        "c1ccc2[nH]ccc2c1",            # Indole
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # Caffeine
    ]

    t0 = time.perf_counter()
    transformer = ZAOTransformer(
        device="cuda",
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
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    groups = scaffold_groups(smiles)

    print(f"Embedding shape: {X.shape}, dtype: {X.dtype}")
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"L2 norms: {norms.tolist()}")
    print(f"Peak CUDA memory allocated: {peak_vram_mib:.1f} MiB")
    print(f"Scaffold groups: {groups}")


if __name__ == "__main__":
    main()
