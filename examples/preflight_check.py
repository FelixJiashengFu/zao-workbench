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
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.advisor import audit_dataset, inspect_smiles_eligibility
from app.csv_safety import sanitize_csv_row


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
    return inspect_smiles_eligibility(smi)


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

    smiles_list = [(row.get(s_col) or "").strip() for row in rows]
    names_list = [((row.get(n_col) or "").strip() if n_col else "") or f"Mol_{idx + 1}" for idx, row in enumerate(rows)]
    targets_list = [(row.get(t_col) or "").strip() for row in rows] if t_col else None

    audit = audit_dataset(
        smiles_list,
        names=names_list,
        targets=targets_list,
        max_rows=None,
        max_seconds=None,
        include_groups=True,
    )

    valid_rdkit = audit["valid_rdkit"]
    n_eligible = audit["eligible_count"]
    pass_rate = 100.0 * n_eligible / total

    print(f"=== ZAO Preflight Audit: {in_path.name} ===")
    print(f"Total rows:           {total}")
    print(f"RDKit-valid SMILES:   {valid_rdkit} ({100.0 * valid_rdkit / total:.1f}%)")
    print(f"ZAO-eligible rows:    {n_eligible} ({pass_rate:.1f}%)")

    failure_breakdown = audit["failure_breakdown"]
    if failure_breakdown:
        print("Failure breakdown:")
        for k, cnt in failure_breakdown.items():
            print(f"  - {k}: {cnt}")

    dedup_indices = audit["dedup_indices"]
    dedup_parents = audit["dedup_parents"]
    dedup_rows = [(rows[i], std) for i, std in zip(dedup_indices, dedup_parents, strict=True)]

    print(f"Unique parent mols:   {len(dedup_rows)} (colliding parent groups: {audit['salt_collision_groups']})")
    if audit["salt_collision_groups"] > 0:
        print("Duplicate/salt-collision examples:")
        for ex in audit["salt_collision_examples"]:
            print(f"  * {ex}")
        if t_col:
            print(f"Target label conflicts among duplicates: {audit['target_conflicts']}")

    if not dedup_rows:
        print("WARNING: No ZAO-eligible molecules remain after filtering.")
        return

    gen_unique = audit["generic_scaffolds"]
    mur_unique = audit["murcko_scaffolds"]
    max_cluster_cnt = audit["max_scaffold_count"]
    max_cluster_pct = 100.0 * max_cluster_cnt / len(dedup_rows)
    rec_cv = audit["recommended_cv"]

    print(f"Unique scaffolds:     generic={gen_unique} | murcko={mur_unique}")
    print(f"Largest generic cluster: {max_cluster_cnt}/{len(dedup_rows)} ({max_cluster_pct:.1f}%)")
    if audit["dominant_scaffold_warning"]:
        print("WARNING: Largest scaffold cluster exceeds 25% of dataset; scaffold CV folds may be uneven.")
    if rec_cv < 2:
        print("WARNING: Fewer than 2 unique generic scaffolds; scaffold-grouped CV cannot run.")
    else:
        print(f"Recommended max CV folds (generic scaffold): {rec_cv}")

    if args.save_clean:
        out_path = Path(args.save_clean)
        primary_groups = audit["gen_groups"] if args.scaffold == "generic" else audit["mur_groups"]
        out_fields = list(fieldnames)
        for extra_col in ("canonical_smiles", "scaffold"):
            if extra_col not in out_fields:
                out_fields.append(extra_col)
        safe_headers = sanitize_csv_row(out_fields)
        if len(set(safe_headers)) != len(safe_headers):
            raise ValueError("Clean CSV column names collide after formula sanitization")
        # DictReader stores surplus cells under None. Reject them before opening the output.
        if any(None in row for row, _ in dedup_rows):
            raise ValueError("Cannot export a CSV row with more fields than its header")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(safe_headers)
            for (row, std), scaf in zip(dedup_rows, primary_groups, strict=True):
                out_row = dict(row)
                out_row["canonical_smiles"] = std
                out_row["scaffold"] = str(scaf)
                writer.writerow(sanitize_csv_row(out_row.get(col, "") for col in out_fields))
        print(f"Saved {len(dedup_rows)} cleaned rows to: {out_path}")


if __name__ == "__main__":
    main()
