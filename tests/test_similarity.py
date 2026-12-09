"""Unit tests for app/similarity.py.

Library discovery is standard-library only and always runs; the numeric tests
need numpy and are skipped without it.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import similarity as sim  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def write_csv(path: Path, header: list[str], rows: list[list[str]], trailing_newline: bool = True) -> None:
    lines = [",".join(header)] + [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if trailing_newline else ""), encoding="utf-8")


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pair_is_usable(self):
        (self.out / "lib.npy").write_bytes(b"\x93NUMPY")
        write_csv(self.out / "lib.csv", ["name", "smiles", "zao0", "zao1", "zao2"], [["A", "C", "1", "2", "3"]] * 4)
        info = sim.discover_libraries(self.out)[0]
        self.assertTrue(info["usable"])
        self.assertEqual((info["n_molecules"], info["dim"]), (4, 3))

    def test_row_count_without_trailing_newline(self):
        write_csv(self.out / "x.csv", ["name", "smiles", "zao0"], [["A", "C", "1"]] * 5, trailing_newline=False)
        self.assertEqual(sim._count_csv_rows(self.out / "x.csv"), 5)

    def test_missing_csv_or_wrong_header_is_flagged(self):
        (self.out / "orphan.npy").write_bytes(b"x")
        (self.out / "pred.npy").write_bytes(b"x")
        write_csv(self.out / "pred.csv", ["name", "smiles", "prediction"], [["A", "C", "1.0"]])
        info = {i["stem"]: i for i in sim.discover_libraries(self.out)}
        self.assertFalse(info["orphan"]["usable"])
        self.assertIn(".csv", info["orphan"]["reason"])
        self.assertFalse(info["pred"]["usable"])
        self.assertIn("zao", info["pred"]["reason"])

    def test_resolve_library_rejects_traversal(self):
        for bad in ("../x", "a/b", "a\\b", ""):
            with self.assertRaises(sim.LibraryError):
                sim.resolve_library(self.out, bad)
        with self.assertRaises(sim.LibraryError):
            sim.resolve_library(self.out, "does_not_exist")

    def test_read_index_skips_vectors(self):
        write_csv(self.out / "l.csv", ["name", "smiles", "zao0"], [["A", "CCO", "1"], ["B", "c1ccccc1", "2"]])
        self.assertEqual(sim.read_library_index(self.out / "l.csv"), (["A", "B"], ["CCO", "c1ccccc1"]))

    def test_read_index_errors_on_empty_or_missing_columns(self):
        empty = self.out / "empty.csv"
        empty.write_bytes(b"")
        with self.assertRaises(sim.LibraryError):
            sim.read_library_index(empty)

        missing = self.out / "missing.csv"
        write_csv(missing, ["id", "zao0"], [["1", "0.5"]])
        with self.assertRaises(sim.LibraryError):
            sim.read_library_index(missing)

    def test_read_index_edge_cases_and_layouts(self):
        # embedding_csv layout with quoted commas, escaped quotes, embedded newline,
        # UTF-8 names, empty lines, short malformed rows, and CRLF endings.
        emb = self.out / "edge.csv"
        emb.write_bytes(
            (
                "name,smiles,zao0,zao1\r\n"
                '"aspirin, USP",CC(=O)Oc1ccccc1C(=O)O,0.1,0.2\r\n'
                '"mol ""alpha""",CCO,0.3,0.4\r\n'
                "\r\n"
                "\n"
                '"multi\nline",CCN,0.5,0.6\r\n'
                "阿司匹林-β,c1ccccc1,0.7,0.8\r\n"
                "short_only_name\r\n"
                "no_trailing_nl,CCC,0.9,1.0"
            ).encode("utf-8")
        )
        with emb.open("r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            next(r)
            ref_rows = [row for row in r if row]
        ref_names = [row[0] if len(row) > 0 else "" for row in ref_rows]
        ref_smiles = [row[1] if len(row) > 1 else "" for row in ref_rows]
        self.assertEqual(sim.read_library_index(emb), (ref_names, ref_smiles))

        # index_csv layout with reversed/offset columns and CRLF endings.
        idx = self.out / "edge_index.csv"
        idx.write_bytes(
            (
                "index,smiles,name,ok\r\n"
                '0,CCO,"ethanol, pure",1\r\n'
                '1,CCN,"ethyl ""amine""",1\r\n'
                "\r\n"
                "2,CCC\r\n"
                "3,c1ccccc1,苯,1"
            ).encode("utf-8")
        )
        self.assertEqual(
            sim.read_library_index(idx),
            (["ethanol, pure", 'ethyl "amine"', "", "苯"], ["CCO", "CCN", "CCC", "c1ccccc1"]),
        )

    def test_read_index_2050_columns_parity_with_csv_reader(self):
        wide = self.out / "wide.csv"
        vec = [f"{i * 0.001:.9g}" for i in range(2048)]
        header = ["name", "smiles"] + [f"zao{i}" for i in range(2048)]
        rows = [
            ["plain_mol", "CCO"] + vec,
            ["quoted, name", "c1ccccc1"] + vec,
            ['escaped "quote" name', "CC(=O)O"] + vec,
            ["中文分子", "CCN"] + vec,
        ]
        with wide.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        with wide.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            expected_names = []
            expected_smiles = []
            for row in reader:
                if not row:
                    continue
                expected_names.append(row[0])
                expected_smiles.append(row[1])

        self.assertEqual(sim.read_library_index(wide), (expected_names, expected_smiles))

    def test_streaming_index_layout_is_usable(self):
        """examples/stream_encode_library.py writes <prefix>.npy + <prefix>_index.csv."""
        npy = self.out / "demo_lib_zao.npy"
        # Hand-written v1 .npy header: shape (3, 4) float32, no numpy needed.
        header = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }"
        header += " " * (63 - len(header) % 64) + "\n"
        npy.write_bytes(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode() + b"\0" * 48)
        write_csv(self.out / "demo_lib_zao_index.csv", ["index", "name", "smiles", "ok"],
                  [["0", "A", "CCO", "1"], ["1", "B", "CCN", "0"], ["2", "C", "CCC", "1"]])
        self.assertEqual(sim.npy_shape(npy), (3, 4))
        info = sim.discover_libraries(self.out)[0]
        self.assertTrue(info["usable"], info["reason"])
        self.assertEqual((info["n_molecules"], info["dim"], info["layout"]), (3, 4, "index_csv"))
        _, csv_path = sim.resolve_library(self.out, "demo_lib_zao")
        self.assertEqual(sim.read_library_index(csv_path), (["A", "B", "C"], ["CCO", "CCN", "CCC"]))

    def test_row_mismatch_is_flagged(self):
        npy = self.out / "m.npy"
        header = "{'descr': '<f4', 'fortran_order': False, 'shape': (5, 2), }"
        header += " " * (63 - len(header) % 64) + "\n"
        npy.write_bytes(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode())
        write_csv(self.out / "m_index.csv", ["index", "name", "smiles", "ok"], [["0", "A", "C", "1"]])
        info = sim.discover_libraries(self.out)[0]
        self.assertFalse(info["usable"])
        self.assertIn("不匹配", info["reason"])

    def test_round_or_none(self):
        self.assertIsNone(sim.round_or_none(float("nan")))
        self.assertIsNone(sim.round_or_none("x"))
        self.assertEqual(sim.round_or_none(0.123456, 3), 0.123)

    def test_appledouble_npy_files_are_ignored(self):
        (self.out / "lib.npy").write_bytes(b"\x93NUMPY")
        write_csv(self.out / "lib.csv", ["name", "smiles", "zao0", "zao1"], [["A", "C", "1", "2"]])
        (self.out / "._lib.npy").write_bytes(b"\x00\x05\x16\x07\xff\xfe")
        discovered = sim.discover_libraries(self.out)
        self.assertEqual([d["stem"] for d in discovered], ["lib"])


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class NumericTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.np = np
        rng = np.random.default_rng(7)
        self.centers = rng.normal(size=(3, 32))
        blobs = [c + 0.05 * rng.normal(size=(20, 32)) for c in self.centers]
        self.X = np.vstack(blobs).astype(np.float32)
        self.truth = np.repeat(np.arange(3), 20)
        self.U = sim.normalize_rows(self.X)

    def test_normalize_rows_keeps_zero_rows_finite(self):
        m = self.np.zeros((2, 4), dtype=self.np.float32)
        m[1, 0] = 3.0
        out = sim.normalize_rows(m)
        self.assertTrue(self.np.isfinite(out).all())
        self.assertAlmostEqual(float(self.np.linalg.norm(out[1])), 1.0, places=6)

    def test_cosine_top_k_finds_own_blob(self):
        scores = sim.cosine_scores(self.X[3], self.U)
        top = sim.top_k_indices(scores, 5, exclude={3})
        self.assertNotIn(3, top)
        self.assertTrue(all(self.truth[i] == 0 for i in top))
        self.assertEqual(sim.top_k_indices(scores, 0), [])

    def test_zero_query_is_rejected(self):
        with self.assertRaises(sim.LibraryError):
            sim.cosine_scores(self.np.zeros(32), self.U)

    def test_kmeans_recovers_blobs(self):
        labels, centers, inertia = sim.kmeans(self.U, 3, seed=0)
        # Each true blob maps to exactly one predicted cluster.
        for b in range(3):
            self.assertEqual(len(set(labels[self.truth == b].tolist())), 1)
        self.assertEqual(len(set(labels.tolist())), 3)
        self.assertGreater(sim.silhouette_cosine(self.U, labels), 0.9)
        reps = sim.cluster_representatives(self.U, labels, centers)
        self.assertEqual(len(reps), 3)

    def test_kmeans_clamps_k(self):
        labels, centers, _ = sim.kmeans(self.U[:2], 10)
        self.assertEqual(centers.shape[0], 2)

    def test_silhouette_undefined_cases(self):
        self.assertIsNone(sim.silhouette_cosine(self.U, self.np.zeros(60, dtype=int)))

    def test_maxmin_spans_all_blobs_and_is_deterministic(self):
        picks = sim.maxmin_pick(self.U, 3)
        self.assertEqual(sorted(self.truth[picks].tolist()), [0, 1, 2])
        self.assertEqual(picks, sim.maxmin_pick(self.U, 3))
        self.assertEqual(len(set(sim.maxmin_pick(self.U, 100))), 60)  # clamped, no repeats
        spread = sim.pick_spread(self.U, picks)
        self.assertGreater(spread["min_distance"], 0.5)

    def test_pca_shapes(self):
        coords, ratio = sim.pca_2d(self.U)
        self.assertEqual(len(coords), 60)
        self.assertAlmostEqual(sum(ratio), sum(ratio))  # finite
        self.assertLessEqual(sum(ratio), 1.0 + 1e-6)

    def test_load_matrix_validates_shape(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.npy"
            self.np.save(p, self.np.zeros(5))
            with self.assertRaises(sim.LibraryError):
                sim.load_matrix(p)
            self.np.save(p, self.np.zeros((3, 4), dtype=self.np.float64))
            self.assertEqual(sim.load_matrix(p).dtype, self.np.float32)


if __name__ == "__main__":
    unittest.main()
