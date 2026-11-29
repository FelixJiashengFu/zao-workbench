"""Pre-experiment dataset QC, ZAO domain coverage, and anti-leakage audit.

Checks:
  1. SMILES validity and ZAO chemical-domain eligibility:
     - 100 < MW < 1,000 Da
     - Explicit-H atom count <= 100
     - MMFF94 force-field coverage
  2. Salt/neutralization parent collisions via ``zao.preprocess.standardize.standardize_smiles``
     (with optional target conflict check when ``--target-col`` is provided).
  3. Scaffold diversity (``generic`` and ``murcko``), max cluster share warning (>25%),
     and recommended max CV folds.
  4. Optional export of a cleaned, deduplicated, ZAO-eligible CSV (``--save-clean``).
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from zao import scaffold_groups
from zao.preprocess.standardize import standardize_smiles


def load_records(
    input_path: Path,
    smiles_col: str,
    name_col: str | None,
    target_col: str | None,
) -> tuple[list[dict[str, str]], list[str]]:
    """Load rows from .csv or .smi/.txt into normalized dictionaries."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or smiles_col not in reader.fieldnames:
                raise ValueError(f"Column {smiles_col!r} not found in {input_path}")
            if target_col and target_col not in reader.fieldnames:
                raise ValueError(f"Target column {target_col!r} not found in {input_path}")
            if name_col and name_col not in reader.fieldnames:
                raise ValueError(f"Name column {name_col!r} not found in {input_path}")
            rows = [dict(r) for r in reader]
            return rows, list(reader.fieldnames)

    rows = []
    with input_path.open("r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            smi = parts[0]
            nm = parts[1] if len(parts) > 1 else f"Mol_{idx + 1}"
            rows.append({"name": nm, "smiles": smi})
    return rows, ["name", "smiles"]


def inspect_row(smi: str) -> tuple[bool, str, str | None]:
    """Return (eligible, reason_code, canonical_parent_smiles)."""
    if not smi:
        return False, "empty_smiles", None
    raw_mol = Chem.MolFromSmiles(smi)
    if raw_mol is None:
        return False, "invalid_smiles", None

    mw_raw = Descriptors.MolWt(raw_mol)
    std = standardize_smiles(smi)
    if std is None:
        if not (100.0 < mw_raw < 1000.0):
            return False, "mw_out_of_range", None
        return False, "standardize_failed", None

    std_mol = Chem.AddHs(Chem.MolFromSmiles(std))
    n_atoms = std_mol.GetNumAtoms()
    mw = Descriptors.MolWt(std_mol)
    if not (100.0 < mw < 1000.0):
        return False, "mw_out_of_range", std
    if n_atoms > 100:
        return False, "atoms_gt_100", std
    if AllChem.MMFFGetMoleculeProperties(std_mol) is None:
        return False, "missing_mmff94", std
    return True, "ok", std


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight QC and anti-leakage audit for ZAO datasets.")
    parser.add_argument("--input", required=True, help="Path to .csv, .smi, or .txt dataset.")
    parser.add_argument("--smiles-col", default="smiles", help="SMILES column name for CSV input (default: smiles).")
    parser.add_argument("--name-col", default=None, help="Optional molecule name/ID column for CSV input.")
    parser.add_argument("--target-col", default=None, help="Optional target column to audit duplicate label conflicts.")
    parser.add_argument("--scaffold", choices=("generic", "murcko"), default="generic", help="Primary scaffold type for clean export.")
    parser.add_argument("--save-clean", default=None, help="Optional output CSV path for deduplicated ZAO-eligible rows.")
    args = parser.parse_args()

    in_path = Path(args.input)
    is_csv = in_path.suffix.lower() == ".csv"
    s_col = args.smiles_col if is_csv else "smiles"
    n_col = args.name_col if is_csv else "name"
    t_col = args.target_col if is_csv else None

    rows, fieldnames = load_records(in_path, s_col, n_col, t_col)
    total = len(rows)
    if total == 0:
        raise ValueError(f"No records found in {in_path}")

    reasons: Counter[str] = Counter()
    eligible_rows: list[tuple[dict[str, str], str]] = []
    parent_groups: dict[str, list[tuple[int, str, str | None]]] = defaultdict(list)

    for idx, row in enumerate(rows):
        smi = (row.get(s_col) or "").strip()
        nm = (row.get(n_col) or "").strip() if n_col else f"Mol_{idx + 1}"
        tgt = (row.get(t_col) or "").strip() if t_col else None
        ok, reason, std = inspect_row(smi)
        reasons[reason] += 1
        if ok and std is not None:
            parent_groups[std].append((idx, nm or f"Mol_{idx + 1}", tgt))
            eligible_rows.append((row, std))

    valid_rdkit = total - reasons["empty_smiles"] - reasons["invalid_smiles"]
    n_eligible = reasons["ok"]
    pass_rate = 100.0 * n_eligible / total

    print(f"=== ZAO Preflight Audit: {in_path.name} ===")
    print(f"Total rows:           {total}")
    print(f"RDKit-valid SMILES:   {valid_rdkit} ({100.0 * valid_rdkit / total:.1f}%)")
    print(f"ZAO-eligible rows:    {n_eligible} ({pass_rate:.1f}%)")

    fail_keys = [k for k in ("empty_smiles", "invalid_smiles", "mw_out_of_range", "atoms_gt_100", "missing_mmff94", "standardize_failed") if reasons[k] > 0]
    if fail_keys:
        print("Failure breakdown:")
        for k in fail_keys:
            print(f"  - {k}: {reasons[k]}")

    # Deduplication & salt-collision audit
    collisions = {p: items for p, items in parent_groups.items() if len(items) > 1}
    dedup_rows: list[tuple[dict[str, str], str]] = []
    seen_parents: set[str] = set()
    for row, std in eligible_rows:
        if std not in seen_parents:
            seen_parents.add(std)
            dedup_rows.append((row, std))

    print(f"Unique parent mols:   {len(dedup_rows)} (colliding parent groups: {len(collisions)})")
    if collisions:
        conflict_count = 0
        examples = []
        for std, items in list(collisions.items()):
            tgts = {t for _, _, t in items if t is not None and t != ""}
            if t_col and len(tgts) > 1:
                conflict_count += 1
            if len(examples) < 5:
                names_str = ", ".join(nm for _, nm, _ in items[:4])
                examples.append(f"{names_str} -> {std}")
        print("Duplicate/salt-collision examples:")
        for ex in examples:
            print(f"  * {ex}")
        if t_col:
            print(f"Target label conflicts among duplicates: {conflict_count}")

    if not dedup_rows:
        print("WARNING: No ZAO-eligible molecules remain after filtering.")
        return

    dedup_smiles = [std for _, std in dedup_rows]
    gen_groups = scaffold_groups(dedup_smiles, scaffold="generic")
    mur_groups = scaffold_groups(dedup_smiles, scaffold="murcko")

    _, gen_counts = np.unique(gen_groups, return_counts=True)
    _, mur_counts = np.unique(mur_groups, return_counts=True)
    gen_unique = int(len(gen_counts))
    mur_unique = int(len(mur_counts))
    max_cluster_cnt = int(gen_counts.max())
    max_cluster_pct = 100.0 * max_cluster_cnt / len(dedup_smiles)
    rec_cv = min(5, gen_unique)

    print(f"Unique scaffolds:     generic={gen_unique} | murcko={mur_unique}")
    print(f"Largest generic cluster: {max_cluster_cnt}/{len(dedup_smiles)} ({max_cluster_pct:.1f}%)")
    if max_cluster_pct > 25.0:
        print("WARNING: Largest scaffold cluster exceeds 25% of dataset; scaffold CV folds may be uneven.")
    if rec_cv < 2:
        print("WARNING: Fewer than 2 unique generic scaffolds; scaffold-grouped CV cannot run.")
    else:
        print(f"Recommended max CV folds (generic scaffold): {rec_cv}")

    if args.save_clean:
        out_path = Path(args.save_clean)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        primary_groups = gen_groups if args.scaffold == "generic" else mur_groups
        out_fields = list(fieldnames)
        for extra_col in ("canonical_smiles", "scaffold"):
            if extra_col not in out_fields:
                out_fields.append(extra_col)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=out_fields)
            writer.writeheader()
            for (row, std), scaf in zip(dedup_rows, primary_groups, strict=True):
                out_row = dict(row)
                out_row["canonical_smiles"] = std
                out_row["scaffold"] = str(scaf)
                writer.writerow(out_row)
        print(f"Saved {len(dedup_rows)} cleaned rows to: {out_path}")


if __name__ == "__main__":
    main()
