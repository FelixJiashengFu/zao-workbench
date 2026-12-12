"""Test the fixed public compound lookup commands offline."""
import hashlib
import json
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from app import catalog


class CatalogTests(unittest.TestCase):
    def test_pinned_clients(self):
        for name, digest in [
            ("pubchem", "d351bb4187663de81cf30af1b51ed0d83cc7caeaffd81cfcfb57f57f88f0b085"),
            ("chembl", "b4b07a1e51e278b616a154e4bf74074fdca6dd48b6a874c7cf61337fc3342096"),
        ]:
            self.assertEqual(hashlib.sha256((catalog._CLIENTS / f"{name}_api.py").read_bytes()).hexdigest(), digest)

    def test_only_known_sources_compound_names_and_ids(self):
        for name in ("", "--help", "../secret", "A\nB", "https://x", "a?x=3", "a" * 101):
            with self.subTest(name=name), self.assertRaises(catalog.LookupError):
                catalog._arguments("pubchem", name)
        with self.assertRaises(catalog.LookupError):
            catalog._arguments("custom", "aspirin")
        self.assertEqual(catalog._arguments("pubchem", "aspirin"), ["resolve", "--name", "aspirin"])
        self.assertIn("/cid/2244/", catalog._arguments("pubchem", "2244")[-1])
        self.assertEqual(catalog._arguments("chembl", "chembl25"), ["molecule", "--id", "CHEMBL25"])

    def test_extraction_and_empty_results(self):
        raw = {"PropertyTable": {"Properties": [{"CID": 1, "SMILES": "C", "InChIKey": "X"},
                                                {"CID": "oops/id", "SMILES": "C"}]}}
        for payload in (raw, {"properties": raw}):
            row, = catalog._rows("pubchem", "example", payload)
            self.assertEqual(row["url"], "https://pubchem.ncbi.nlm.nih.gov/compound/1")
            self.assertEqual(row["smiles"], "C")
        entry = {"molecule_chembl_id": "CHEMBL25", "molecule_structures": {"canonical_smiles": "CCO"}}
        for payload in (entry, {"molecules": [{}, entry, {**entry, "molecule_structures": None}]}):
            row, = catalog._rows("chembl", "example", payload)
            self.assertEqual(row["id"], "CHEMBL25")
            self.assertEqual(row["smiles"], "CCO")
        self.assertEqual(catalog._rows("chembl", "example", {}), [])

    def test_private_temporary_output_is_deleted_and_timeout_is_bounded(self):
        paths = []

        def run(command, **kwargs):
            self.assertFalse(kwargs.get("shell"))
            self.assertLessEqual(kwargs["timeout"], 30)
            output = Path(command[-1])
            self.assertEqual(output.parent, Path(kwargs["cwd"]))
            paths.append(output)
            output.write_text(json.dumps({"molecules": []}))
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(catalog.importlib.util, "find_spec", return_value=True), \
             mock.patch.object(catalog.subprocess, "run", side_effect=run), \
             mock.patch.object(catalog, "_last_request", -1):
            self.assertEqual(catalog.lookup("chembl", "example"), [])
            self.assertFalse(paths[0].exists())
            with self.assertRaises(catalog.LookupError) as error:
                catalog.lookup("chembl", "example")
            self.assertEqual(error.exception.status, 429)
