"""Constant-memory streaming encoder for large molecular libraries (10k - 1M+ SMILES).

Uses ``ZAOTransformer.stream()`` and ``numpy.lib.format.open_memmap`` so host RAM
stays bounded by ``--chunk-size`` regardless of total library size.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from zao import ZAOTransformer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.csv_safety import sanitize_csv_row


def iter_input_records(input_path: Path, smiles_col: str, name_col: str | None) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or smiles_col not in reader.fieldnames:
                raise ValueError(f"Column {smiles_col!r} not found in {input_path}")
            for i, row in enumerate(reader):
                smi = (row.get(smiles_col) or "").strip()
                if not smi:
                    continue
                nm = (row.get(name_col) or "").strip() if name_col else f"Mol_{i + 1}"
                records.append((nm or f"Mol_{i + 1}", smi))
    else:
        with input_path.open("r", encoding="utf-8-sig") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                smi = parts[0]
                nm = parts[1] if len(parts) > 1 else f"Mol_{i + 1}"
                records.append((nm, smi))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-encode a large SMILES library with ZAO.")
    parser.add_argument("--input", required=True, help="Path to .smi, .txt, or .csv file.")
    parser.add_argument("--smiles-col", default="smiles", help="SMILES column name for CSV input.")
    parser.add_argument("--name-col", default=None, help="Optional molecule name/ID column for CSV input.")
    parser.add_argument("--output-prefix", required=True, help="Output prefix (writes <prefix>.npy and <prefix>_index.csv).")
    parser.add_argument("--num-conformers", type=int, default=10, help="Conformers per molecule (default: 10).")
    parser.add_argument("--batch-size", type=int, default=16, help="Forward-pass batch size (16 safe for 8GB VRAM).")
    parser.add_argument("--chunk-size", type=int, default=200, help="Molecules per conformer-generation chunk.")
    parser.add_argument("--n-jobs", type=int, default=4, help="CPU worker processes for standardization.")
    parser.add_argument("--backend", choices=("auto", "gpu", "cpu"), default="auto", help="Conformer generation backend.")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    npy_path = Path(f"{out_prefix}.npy")
    index_path = Path(f"{out_prefix}_index.csv")

    records = iter_input_records(in_path, args.smiles_col, args.name_col)
    if not records:
        raise ValueError(f"No valid SMILES records found in {in_path}")

    n_total = len(records)
    print(f"Loaded {n_total:,} molecules from {in_path}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    transformer = ZAOTransformer(
        device="auto",
        conformer_backend=args.backend,
        num_conformers=args.num_conformers,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        n_jobs=args.n_jobs,
        show_progress=True,
    )

    emb_mmap = np.lib.format.open_memmap(
        str(npy_path),
        mode="w+",
        dtype=np.float32,
        shape=(n_total, 2048),
    )

    t0 = time.perf_counter()
    valid_count = 0
    failed_count = 0

    with index_path.open("w", encoding="utf-8", newline="") as idx_f:
        writer = csv.writer(idx_f)
        writer.writerow(["index", "name", "smiles", "ok"])

        smiles_iter = (smi for _, smi in records)
        for i, ((nm, smi), (_, emb)) in enumerate(zip(records, transformer.stream(smiles_iter), strict=True)):
            if emb is None:
                emb_mmap[i] = np.nan
                failed_count += 1
                writer.writerow(sanitize_csv_row([i, nm, smi, 0]))
            else:
                emb_mmap[i] = emb
                valid_count += 1
                writer.writerow(sanitize_csv_row([i, nm, smi, 1]))

    emb_mmap.flush()
    del emb_mmap

    elapsed = time.perf_counter() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(
        f"Done in {elapsed:.2f}s | valid={valid_count:,}/{n_total:,} | failed={failed_count:,} | "
        f"peak_vram={peak_vram:.1f} MiB"
    )
    print(f"Saved embeddings: {npy_path}")
    print(f"Saved index:      {index_path}")


if __name__ == "__main__":
    main()
