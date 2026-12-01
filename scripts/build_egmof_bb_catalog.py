"""Build the bundled EGMOF organic building-block catalog for ZAO Molecular Workbench.

Reads ``metal_node.txt``, ``metal_edge.txt``, and ``bb2selfies.pkl`` from a
local ``EGMOF/src/egmof/desc2mof/data`` directory, decodes each organic
building-block SELFIES string into canonical ``smiles_lr`` via ``selfies`` and
``rdkit`` (retaining ``[Lr]`` dummy attachment points), and writes
``app/data/egmof_organic_bbs.json``.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import selfies as sf
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "app" / "data" / "egmof_organic_bbs.json"


def _clean_text_lines(path: Path) -> list[str]:
    return sorted({line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()})


def build_catalog(data_dir: Path) -> dict[str, object]:
    metal_nodes = _clean_text_lines(data_dir / "metal_node.txt")
    metal_edges = _clean_text_lines(data_dir / "metal_edge.txt")

    with (data_dir / "bb2selfies.pkl").open("rb") as fh:
        bb2selfies: dict[str, str] = pickle.load(fh)

    organic_bbs: dict[str, dict[str, object]] = {}
    for bb_id in sorted(bb2selfies):
        selfies_str = str(bb2selfies[bb_id]).strip()
        cn = selfies_str.count("[Lr]")
        decoded_smiles = sf.decoder(selfies_str)
        mol = Chem.MolFromSmiles(decoded_smiles)
        if mol is None:
            raise ValueError(f"RDKit failed to parse decoded SMILES for {bb_id}: {decoded_smiles}")
        mol = Chem.RemoveHs(mol)
        smiles_lr = Chem.MolToSmiles(mol, canonical=True)
        lr_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 103)
        if lr_atoms != cn:
            raise ValueError(
                f"Attachment count mismatch for {bb_id}: SELFIES has {cn} [Lr], RDKit mol has {lr_atoms}"
            )
        kind = "edge" if cn == 2 else "node"
        organic_bbs[bb_id] = {
            "kind": kind,
            "cn": int(cn),
            "selfies": selfies_str,
            "smiles_lr": smiles_lr,
        }

    return {
        "schema_version": 1,
        "source": "Yeonghun1675/EGMOF (MIT) src/egmof/desc2mof/data",
        "metal_nodes": metal_nodes,
        "metal_edges": metal_edges,
        "organic_bbs": organic_bbs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--egmof-data-dir",
        type=Path,
        required=True,
        help="Path to EGMOF/src/egmof/desc2mof/data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    catalog = build_catalog(args.egmof_data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {args.output} "
        f"(metal_nodes={len(catalog['metal_nodes'])}, "
        f"metal_edges={len(catalog['metal_edges'])}, "
        f"organic_bbs={len(catalog['organic_bbs'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
