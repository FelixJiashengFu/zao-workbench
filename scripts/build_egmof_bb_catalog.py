"""Build the bundled EGMOF organic building-block catalog for ZAO Molecular Workbench.

Reads ``metal_node.txt``, ``metal_edge.txt``, and ``bb2selfies.json`` (falling
back to a restricted-unpickler read of ``bb2selfies.pkl``) from a local
``EGMOF/src/egmof/desc2mof/data`` directory, decodes each organic
building-block SELFIES string into canonical ``smiles_lr`` via ``selfies`` and
``rdkit`` (retaining ``[Lr]`` dummy attachment points), and writes
``app/data/egmof_organic_bbs.json``.

Since schema v2 the catalog also records how every metal node / metal edge
connects to organic building blocks (``metal_links``). The class is read from
the PORMAKE building-block library (``pormake/database/bbs/*.xyz``): PORMAKE
puts each connection point ``X`` about half a bond length away from the atom it
belongs to, and the two ``X`` points of a node and a linker are merged during
assembly. For a carboxylate node the carboxylate carbon (with both oxygens)
belongs to the *metal node*, so an organic ``[Lr]`` site bonded to carbon
really is a ``-COOH`` attachment. For porphyrin, azolate or N-donor nodes that
assumption does not hold, and the workbench flags the capped ligand as
low-confidence.

``selfies`` / ``rdkit`` are imported lazily so the pure parsing helpers can be
unit-tested without third-party packages.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "app" / "data" / "egmof_organic_bbs.json"
SCHEMA_VERSION = 2

# Elements treated as metals when classifying PORMAKE connection points.
METAL_SYMBOLS = frozenset(
    """
    Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn
    Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Th U
    """.split()
)


def classify_connection_site(element: str, neighbor_elements: list[str]) -> str:
    """Classify the atom that owns one PORMAKE ``X`` connection point.

    Args:
        element: Element symbol of the atom bonded to ``X``.
        neighbor_elements: Element symbols bonded to that atom, excluding ``X``.

    Returns:
        ``carboxylate`` (C bearing two O), ``azolate`` (C flanked by two N, as
        in tetrazolate / triazolate rings), ``carbon`` (any other C, e.g. a
        porphyrin meso carbon), ``nitrogen``, ``metal`` or ``other``.
    """
    if element in METAL_SYMBOLS:
        return "metal"
    if element == "C":
        if neighbor_elements.count("O") >= 2:
            return "carboxylate"
        if neighbor_elements.count("N") >= 2:
            return "azolate"
        return "carbon"
    if element == "N":
        return "nitrogen"
    return "other"


def classify_pormake_xyz(text: str) -> str:
    """Return the connection class of a PORMAKE building block from its ``.xyz`` text.

    The PORMAKE format is: atom count, a line with the indices of ``X`` atoms,
    ``count`` atom lines and then ``i j bond_type`` lines. A block whose ``X``
    points all share one class returns that class; otherwise ``mixed``.
    """
    lines = text.splitlines()
    if not lines:
        raise ValueError("empty PORMAKE .xyz text")
    n_atoms = int(lines[0].split()[0])
    elements = [line.split()[0] for line in lines[2 : 2 + n_atoms]]
    if len(elements) != n_atoms:
        raise ValueError("truncated PORMAKE .xyz text")
    bonds: dict[int, set[int]] = defaultdict(set)
    for line in lines[2 + n_atoms :]:
        parts = line.split()
        if len(parts) < 2:
            continue
        i, j = int(parts[0]), int(parts[1])
        bonds[i].add(j)
        bonds[j].add(i)

    site_classes: set[str] = set()
    for idx, element in enumerate(elements):
        if element != "X":
            continue
        owners = [k for k in bonds[idx] if elements[k] != "X"]
        if len(owners) != 1:
            site_classes.add("other")
            continue
        owner = owners[0]
        neighbors = [elements[k] for k in bonds[owner] if k != idx and elements[k] != "X"]
        site_classes.add(classify_connection_site(elements[owner], neighbors))

    if not site_classes:
        return "other"
    return site_classes.pop() if len(site_classes) == 1 else "mixed"


def default_pormake_bbs_dir() -> Path | None:
    """Locate the PORMAKE building-block library of an installed ``pormake`` package."""
    spec = importlib.util.find_spec("pormake")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))) / "database" / "bbs"
    return path if path.is_dir() else None


def build_metal_links(names: list[str], bbs_dir: Path) -> dict[str, str]:
    """Map each metal node / edge name to its connection class (``unknown`` if absent)."""
    links: dict[str, str] = {}
    for name in names:
        xyz_path = bbs_dir / f"{name}.xyz"
        links[name] = classify_pormake_xyz(xyz_path.read_text(encoding="utf-8")) if xyz_path.is_file() else "unknown"
    return links


class _RestrictedDictUnpickler(pickle.Unpickler):
    """Unpickler that rejects every global symbol so only built-in primitives load."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"Forbidden global symbol in pickle stream: {module}.{name}")


def _validate_bb2selfies(data: object, source: Path) -> dict[str, str]:
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dict in {source}, got {type(data).__name__}")
    validated: dict[str, str] = {}
    for key, val in data.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError(
                f"Expected str->str mapping in {source}, got {type(key).__name__}->{type(val).__name__}"
            )
        validated[key] = val
    return validated


def load_bb2selfies(data_dir: Path) -> dict[str, str]:
    """Load the ``bb2selfies`` mapping from ``bb2selfies.json`` or restricted ``bb2selfies.pkl``."""
    json_path = data_dir / "bb2selfies.json"
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return _validate_bb2selfies(data, json_path)

    pkl_path = data_dir / "bb2selfies.pkl"
    if pkl_path.is_file():
        with pkl_path.open("rb") as fh:
            data = _RestrictedDictUnpickler(fh).load()
        return _validate_bb2selfies(data, pkl_path)

    raise FileNotFoundError(f"Neither {json_path} nor {pkl_path} found")


def _clean_text_lines(path: Path) -> list[str]:
    return sorted({line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()})


def build_catalog(data_dir: Path, pormake_bbs_dir: Path) -> dict[str, object]:
    import selfies as sf
    from rdkit import Chem

    metal_nodes = _clean_text_lines(data_dir / "metal_node.txt")
    metal_edges = _clean_text_lines(data_dir / "metal_edge.txt")
    bb2selfies = load_bb2selfies(data_dir)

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
        "schema_version": SCHEMA_VERSION,
        "source": "Yeonghun1675/EGMOF (MIT) src/egmof/desc2mof/data; metal_links from PORMAKE (MIT) database/bbs",
        "metal_nodes": metal_nodes,
        "metal_edges": metal_edges,
        "metal_links": build_metal_links(metal_nodes + metal_edges, pormake_bbs_dir),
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
        "--pormake-bbs-dir",
        type=Path,
        default=None,
        help="Path to pormake/database/bbs (default: the installed pormake package)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    bbs_dir = args.pormake_bbs_dir or default_pormake_bbs_dir()
    if bbs_dir is None or not bbs_dir.is_dir():
        parser.error("PORMAKE building-block library not found; install pormake or pass --pormake-bbs-dir")

    catalog = build_catalog(args.egmof_data_dir, bbs_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {args.output} "
        f"(metal_nodes={len(catalog['metal_nodes'])}, "
        f"metal_edges={len(catalog['metal_edges'])}, "
        f"organic_bbs={len(catalog['organic_bbs'])})"
    )
    counts: dict[str, int] = defaultdict(int)
    for cls in catalog["metal_links"].values():
        counts[cls] += 1
    print("[OK] metal_links: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
