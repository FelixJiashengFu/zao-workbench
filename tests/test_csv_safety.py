"""Unit tests for app/csv_safety.py and library CSV round-trips.

All tests in this module are standard-library only (with optional numpy checks
when numpy is installed) so they always run in dependency-free CI.
"""

from __future__ import annotations

import csv
import importlib.util
import numbers
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import similarity as sim  # noqa: E402
from app.csv_safety import (  # noqa: E402
    FORMULA_LEADING_CHARS,
    needs_csv_sanitization,
    sanitize_csv_cell,
    sanitize_csv_row,
    unsanitize_csv_cell,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class _CustomReal(numbers.Real):
    """Minimal numbers.Real stand-in to verify generic real numeric types without numpy."""

    def __init__(self, value: float):
        self._v = float(value)

    def __float__(self):
        return self._v

    def __trunc__(self):
        return int(self._v)

    def __floor__(self):
        return int(self._v)

    def __ceil__(self):
        return int(self._v)

    def __round__(self, ndigits=None):
        return round(self._v, ndigits)

    def __add__(self, other):
        return NotImplemented

    def __radd__(self, other):
        return NotImplemented

    def __neg__(self):
        return _CustomReal(-self._v)

    def __pos__(self):
        return self

    def __mul__(self, other):
        return NotImplemented

    def __rmul__(self, other):
        return NotImplemented

    def __truediv__(self, other):
        return NotImplemented

    def __rtruediv__(self, other):
        return NotImplemented

    def __pow__(self, other):
        return NotImplemented

    def __rpow__(self, other):
        return NotImplemented

    def __abs__(self):
        return _CustomReal(abs(self._v))

    def __eq__(self, other):
        return self._v == other

    def __lt__(self, other):
        return self._v < other

    def __le__(self, other):
        return self._v <= other

    def __mod__(self, other):
        return NotImplemented

    def __rmod__(self, other):
        return NotImplemented

    def __floordiv__(self, other):
        return NotImplemented

    def __rfloordiv__(self, other):
        return NotImplemented


class SanitizeCsvCellTests(unittest.TestCase):
    def test_formula_prefixes_are_neutralized(self):
        cases = [
            ("=1+1", "'=1+1"),
            ("=CMD|' /C calc'!A0", "'=CMD|' /C calc'!A0"),
            ("+1+1", "'+1+1"),
            ("+SUM(A1:A2)", "'+SUM(A1:A2)"),
            ("-1+1", "'-1+1"),
            ("-2+3+cmd|' /C calc'!A0", "'-2+3+cmd|' /C calc'!A0"),
            ("@SUM(1,2)", "'@SUM(1,2)"),
            ("\t=1+1", "'\t=1+1"),
            ("\tEthanol", "'\tEthanol"),
            ("\t-1.23", "'\t-1.23"),
            ("\r=1+1", "'\r=1+1"),
            ("\rEthanol", "'\rEthanol"),
            ("  =1+1", "'  =1+1"),
            ("  +SUM(A1)", "'  +SUM(A1)"),
            ("  -cmd", "'  -cmd"),
            ("  @SUM(1,2)", "'  @SUM(1,2)"),
            ("-", "'-"),
            ("+", "'+"),
            ("-inf", "'-inf"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                out = sanitize_csv_cell(raw)
                self.assertEqual(out, expected)
                self.assertFalse(out.startswith(FORMULA_LEADING_CHARS))

    def test_numeric_types_and_numeric_strings_are_preserved(self):
        self.assertEqual(sanitize_csv_cell(0), 0)
        self.assertEqual(sanitize_csv_cell(-42), -42)
        self.assertEqual(sanitize_csv_cell(-1.23), -1.23)
        self.assertEqual(sanitize_csv_cell(3.14159), 3.14159)
        self.assertIs(sanitize_csv_cell(True), True)
        self.assertIs(sanitize_csv_cell(False), False)

        custom_neg = _CustomReal(-0.75)
        self.assertIs(sanitize_csv_cell(custom_neg), custom_neg)

        for num_str in ("-1.23", "-0.00045", "-1.23e-05", "-1E+5", "0", "3.14", "+1.23", ".5", "-.5"):
            with self.subTest(num_str=num_str):
                self.assertEqual(sanitize_csv_cell(num_str), num_str)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_numpy_numeric_scalars_are_preserved(self):
        import numpy as np

        neg_int = np.int64(-7)
        neg_float = np.float32(-1.25)
        self.assertIs(sanitize_csv_cell(neg_int), neg_int)
        self.assertIs(sanitize_csv_cell(neg_float), neg_float)

    def test_empty_none_and_normal_strings(self):
        self.assertEqual(sanitize_csv_cell(""), "")
        self.assertEqual(sanitize_csv_cell(None), "")
        self.assertEqual(sanitize_csv_cell("Ethanol"), "Ethanol")
        self.assertEqual(sanitize_csv_cell("c1ccccc1"), "c1ccccc1")
        self.assertEqual(sanitize_csv_cell("CC(=O)Oc1ccccc1C(=O)O"), "CC(=O)Oc1ccccc1C(=O)O")
        self.assertEqual(sanitize_csv_cell("   "), "   ")

    def test_idempotency_avoids_double_prefixing(self):
        for raw in ("=1+1", "+SUM(A1)", "-1+1", "@SUM(1,2)", "\t=1+1", "\r=1+1"):
            once = sanitize_csv_cell(raw)
            twice = sanitize_csv_cell(once)
            self.assertEqual(once, twice)

    def test_unsanitize_reverses_only_formula_prefix(self):
        self.assertEqual(unsanitize_csv_cell("'=1+1"), "=1+1")
        self.assertEqual(unsanitize_csv_cell("'+1+1"), "+1+1")
        self.assertEqual(unsanitize_csv_cell("'-1+1"), "-1+1")
        self.assertEqual(unsanitize_csv_cell("'@SUM(1,2)"), "@SUM(1,2)")
        self.assertEqual(unsanitize_csv_cell("'\tEthanol"), "\tEthanol")
        self.assertEqual(unsanitize_csv_cell("'\rEthanol"), "\rEthanol")
        # Plain text starting with an apostrophe is NOT stripped.
        self.assertEqual(unsanitize_csv_cell("'Ethanol"), "'Ethanol")
        self.assertEqual(unsanitize_csv_cell("'-1.23"), "'-1.23")
        self.assertEqual(unsanitize_csv_cell("Ethanol"), "Ethanol")
        self.assertFalse(needs_csv_sanitization("-1.23"))

    def test_sanitize_csv_row(self):
        row = ["=1+1", "c1ccccc1", -0.456, "-1.23", None, "Ethanol"]
        self.assertEqual(sanitize_csv_row(row), ["'=1+1", "c1ccccc1", -0.456, "-1.23", "", "Ethanol"])

    def test_standalone_script_import_for_wsl_worker(self):
        """app/wsl_worker.py runs as a standalone script with app/ on sys.path."""
        app_dir = str(ROOT / "app")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {app_dir!r}); "
                "from csv_safety import sanitize_csv_cell; "
                "from similarity import pca_2d; "
                "assert callable(pca_2d); "
                "assert sanitize_csv_cell('=1+1') == \"'=1+1\"; "
                "assert sanitize_csv_cell('-1.23') == '-1.23'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class SimilarityCsvRoundTripTests(unittest.TestCase):
    def test_write_rows_csv_sanitizes_and_preserves_numbers(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "search.csv"
            sim.write_rows_csv(
                out,
                ["rank", "name", "smiles", "cosine_similarity", "library_index"],
                [
                    [1, "=1+1", "c1ccccc1", -0.25, 0],
                    [2, "+SUM(A1:A2)", "CCO", 0.9123, 1],
                    [3, "Ethanol", "CCO", "-0.5", 2],
                ],
            )
            with out.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["rank", "name", "smiles", "cosine_similarity", "library_index"])
            self.assertEqual(rows[1], ["1", "'=1+1", "c1ccccc1", "-0.25", "0"])
            self.assertEqual(rows[2], ["2", "'+SUM(A1:A2)", "CCO", "0.9123", "1"])
            self.assertEqual(rows[3], ["3", "Ethanol", "CCO", "-0.5", "2"])

    def test_read_library_index_round_trip_no_double_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            lib_csv = Path(td) / "lib.csv"
            sim.write_rows_csv(
                lib_csv,
                ["name", "smiles", "zao0", "zao1"],
                [
                    ["=1+1", "c1ccccc1", "-0.1234", "0.5678"],
                    ["@SUM(1,2)", "CCO", "-1.5", "2.0"],
                    ["Ethanol", "CCO", "0.1", "0.2"],
                ],
            )
            names, smiles = sim.read_library_index(lib_csv)
            self.assertEqual(names, ["=1+1", "@SUM(1,2)", "Ethanol"])
            self.assertEqual(smiles, ["c1ccccc1", "CCO", "CCO"])

            reexport_csv = Path(td) / "reexport.csv"
            sim.write_rows_csv(
                reexport_csv,
                ["rank", "name", "smiles", "cosine_similarity", "library_index"],
                [[i + 1, nm, smi, -0.1 * (i + 1), i] for i, (nm, smi) in enumerate(zip(names, smiles))],
            )
            with reexport_csv.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[1][1], "'=1+1")
            self.assertEqual(rows[2][1], "'@SUM(1,2)")
            self.assertEqual(rows[3][1], "Ethanol")
            self.assertEqual(rows[1][3], "-0.1")


if __name__ == "__main__":
    unittest.main()
