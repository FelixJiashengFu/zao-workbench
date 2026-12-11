"""4D Virtual Screening / Hit Expansion & Scaffold Hopping using pre-encoded ZAO libraries.

Ranks candidates in a pre-encoded ``.npy`` library by 4D ZAO cosine similarity to
one or more query hit molecules, then computes 2D Morgan (ECFP4) Tanimoto
similarity so true scaffold-hopping candidates (high 4D ZAO, low 2D Tanimoto)
stand out immediately.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from zao import ZAOTransformer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.csv_safety import sanitize_csv_cell, unsanitize_csv_cell


def load_library_index(index_path: Path) -> tuple[list[str], list[str]]:
    names: list[str] = []
    smiles: list[str] = []
    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "smiles" not in reader.fieldnames:
            raise ValueError(f"Index CSV {index_path} must contain a 'smiles' column")
        has_name = "name" in reader.fieldnames
        for i, row in enumerate(reader):
            smi = unsanitize_csv_cell((row.get("smiles") or "").strip()).strip()
            nm = unsanitize_csv_cell((row.get("name") or "").strip()).strip() if has_name else f"Mol_{i + 1}"
            names.append(nm or f"Mol_{i + 1}")
            smiles.append(smi)
    return names, smiles


def main() -> None:
    parser = argparse.ArgumentParser(description="4D scaffold-hopping virtual screen over a ZAO .npy library.")
    parser.add_argument("--query", nargs="+", required=True, help="One or more query SMILES strings.")
    parser.add_argument("--library-npy", required=True, help="Pre-encoded (N, 2048) float32 .npy file.")
    parser.add_argument("--library-index", required=True, help="Matching index CSV containing 'smiles' (and optional 'name').")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top candidates to display (default: 20).")
    parser.add_argument("--hop-min-zao", type=float, default=0.70, help="Min ZAO cosine to flag as scaffold hop.")
    parser.add_argument("--hop-max-tanimoto", type=float, default=0.35, help="Max ECFP4 Tanimoto to flag as scaffold hop.")
    parser.add_argument("--fuse", choices=("max", "mean"), default="max", help="How to combine scores across multiple queries.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for encoding query SMILES.")
    parser.add_argument("--output-csv", default=None, help="Optional path to save ranked hits CSV.")
    args = parser.parse_args()

    lib_emb = np.load(args.library_npy, mmap_mode="r")
    names, lib_smiles = load_library_index(Path(args.library_index))
    if len(lib_smiles) != lib_emb.shape[0]:
        raise ValueError(f"Row count mismatch: index has {len(lib_smiles)} rows, npy has {lib_emb.shape[0]} rows")

    tf = ZAOTransformer(device="auto", batch_size=args.batch_size, n_jobs=4)
    q_emb = tf.transform(args.query)
    if np.isnan(q_emb[:, 0]).any():
        raise ValueError("One or more query SMILES could not be encoded by ZAO.")

    q_norms = np.linalg.norm(q_emb, axis=1, keepdims=True)
    q_unit = q_emb / np.where(q_norms > 1e-12, q_norms, 1.0)

    valid_mask = ~np.isnan(lib_emb[:, 0])
    valid_idx = np.flatnonzero(valid_mask)
    valid_mat = np.asarray(lib_emb[valid_idx], dtype=np.float32)
    l_norms = np.linalg.norm(valid_mat, axis=1, keepdims=True)
    l_unit = valid_mat / np.where(l_norms > 1e-12, l_norms, 1.0)

    sims = l_unit @ q_unit.T  # (N_valid, N_query)
    fused_scores = sims.max(axis=1) if args.fuse == "max" else sims.mean(axis=1)
    best_q_idx = sims.argmax(axis=1)

    order = np.argsort(-fused_scores)
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    query_fps = [fp_gen.GetFingerprint(Chem.MolFromSmiles(q)) for q in args.query]
    query_canon = {Chem.MolToSmiles(Chem.MolFromSmiles(q)) for q in args.query if Chem.MolFromSmiles(q) is not None}

    hits = []
    for pos in order:
        orig_i = int(valid_idx[pos])
        smi = lib_smiles[orig_i]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        if Chem.MolToSmiles(mol) in query_canon:
            continue
        q_i = int(best_q_idx[pos])
        tan_2d = DataStructs.TanimotoSimilarity(query_fps[q_i], fp_gen.GetFingerprint(mol))
        zao_cos = float(fused_scores[pos])
        is_hop = zao_cos >= args.hop_min_zao and tan_2d <= args.hop_max_tanimoto
        hits.append(
            {
                "rank": len(hits) + 1,
                "name": names[orig_i],
                "smiles": smi,
                "zao_cosine": round(zao_cos, 4),
                "ecfp4_tanimoto": round(float(tan_2d), 4),
                "scaffold_hop": is_hop,
            }
        )
        if len(hits) >= args.top_k:
            break

    print(f"{'Rank':>4}  {'Name':<18}  {'ZAO_4D':>7}  {'ECFP4_2D':>8}  {'Hop':>4}  SMILES")
    for h in hits:
        hop_flag = "YES" if h["scaffold_hop"] else "-"
        print(f"{h['rank']:>4}  {h['name'][:18]:<18}  {h['zao_cosine']:>7.4f}  {h['ecfp4_tanimoto']:>8.4f}  {hop_flag:>4}  {h['smiles']}")

    if args.output_csv:
        out_p = Path(args.output_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["rank", "name", "smiles", "zao_cosine", "ecfp4_tanimoto", "scaffold_hop"])
            writer.writeheader()
            writer.writerows({k: sanitize_csv_cell(v) for k, v in h.items()} for h in hits)
        print(f"\nSaved {len(hits)} hits to: {out_p}")


if __name__ == "__main__":
    main()
