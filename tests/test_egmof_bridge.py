"""Unit tests for app/egmof_bridge.py.

The first group is dependency-free (stdlib only) and runs in bare-Python CI.
The second group needs RDKit + SELFIES and is skipped automatically otherwise.
"""

from __future__ import annotations

import importlib.util
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import egmof_bridge as eb  # noqa: E402

HAS_CHEM = importlib.util.find_spec("rdkit") is not None and importlib.util.find_spec("selfies") is not None


def stub_cap(smiles_lr: str, mode: str) -> dict:
    return {
        "capped_smiles": smiles_lr.replace("[Lr]", "C(=O)O" if mode != "h" else ""),
        "cn": smiles_lr.count("[Lr]"),
        "caps_applied": f"stub-{mode}",
    }


def stub_decode(selfies_str: str) -> str:
    lr_count = selfies_str.count("[Lr]")
    if lr_count >= 3:
        return "[Lr]c1nc([Lr])nc([Lr])n1"
    if "[N]" in selfies_str:
        return "[Lr]c1ccc(-c2ccc([Lr])nc2)cn1"
    return "[Lr]c1ccc([Lr])cc1F"


class CatalogTests(unittest.TestCase):
    def test_catalog_integrity(self):
        cat = eb.load_bb_catalog()
        self.assertEqual(len(cat["organic_bbs"]), 248)
        self.assertEqual(len(cat["metal_nodes"]), 534)
        self.assertEqual(len(cat["metal_edges"]), 20)
        self.assertIn("E0", cat["metal_edges"])
        for bb_id, info in cat["organic_bbs"].items():
            self.assertEqual(info["cn"], info["selfies"].count("[Lr]"), bb_id)
            self.assertEqual(info["kind"], "edge" if bb_id.startswith("E") else "node", bb_id)
            self.assertIn("[Lr]", info["smiles_lr"])

    def test_missing_catalog_is_empty(self):
        cat = eb.load_bb_catalog(Path(tempfile.gettempdir()) / "nope_egmof_catalog.json")
        self.assertEqual(cat["organic_bbs"], {})


class ParseMofNameTests(unittest.TestCase):
    def test_known_components(self):
        p = eb.parse_mof_name("tbo+N10+N100+E0")
        self.assertEqual(p["topology"], "tbo")
        self.assertEqual(p["metal_sbus"], ["N100"])
        self.assertEqual(p["direct_edges"], ["E0"])
        self.assertEqual([c["token"] for c in p["organic_components"]], ["N10"])
        self.assertEqual(p["organic_components"][0]["source_kind"], "known_node")

    def test_known_edge_and_cif_suffix(self):
        p = eb.parse_mof_name("pcu+N101+E1.cif")
        self.assertEqual(p["organic_components"][0]["source_kind"], "known_edge")

    def test_novel_selfies_with_plus_inside_brackets(self):
        selfies = "[Lr][C][=N][C][Branch1][C][Lr][=N][C][Branch1][C][Lr][=N][Ring1][Branch2]"
        p = eb.parse_mof_name(f"tbo+{selfies}+N113+E0")
        comp = p["organic_components"][0]
        self.assertEqual(comp["source_kind"], "novel_node")
        self.assertEqual(comp["cn"], 3)
        self.assertIsNone(comp["smiles_lr"])

    def test_unknown_and_missing_lr(self):
        p = eb.parse_mof_name("pcu+FOO+[C][C]")
        reasons = [u["token"] for u in p["unknown_components"]]
        self.assertEqual(reasons, ["FOO", "[C][C]"])


class CliAndParsingTests(unittest.TestCase):
    def test_build_command(self):
        cmd = eb.build_egmof_rs_command("/bin/egmof-rs", "/m", "/o.csv", target=30.0, device="cpu")
        self.assertEqual(cmd[:2], ["/bin/egmof-rs", "generate"])
        self.assertIn("--output", cmd)
        self.assertEqual(cmd[cmd.index("--device") + 1], "cpu")
        self.assertEqual(cmd[cmd.index("--target") + 1], "30.0")

    def test_build_command_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            eb.build_egmof_rs_command("x", "m", "o", sampler="euler")
        with self.assertRaises(ValueError):
            eb.build_egmof_rs_command("x", "m", "o", device="cuda")

    def test_parse_csv_with_header(self):
        rows = eb.parse_egmof_csv("filename,wmse,pred_value\npcu+N101+E1,0.12,24.5\nfcu+N107+E104,0.2,\n")
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["wmse"], 0.12)
        self.assertIsNone(rows[1]["pred_value"])

    def test_parse_plain_lines(self):
        rows = eb.parse_egmof_csv("pcu+N101+E1\n# comment\nfcu+N107+E104\n")
        self.assertEqual([r["filename"] for r in rows], ["pcu+N101+E1", "fcu+N107+E104"])

    def test_parse_stdout_metrics(self):
        out = (
            "[TIME] Model loading              : 0.512 s\n"
            "Prop2Desc (diffusion)     : 1.253 s\n"
            "Desc2MOF  (Beam k=5)     : 6.108 s\n"
            "MOF2Desc  (+Valid+WMSE+RF): 0.048 s\n"
            "Total Generation Time     : 7.410 s\n"
            "Passed WMSE < 0.5 & valid: 55 / 64 (85.9%)\n"
            "Predicted H2 uptake: mean=24.32 g/L, std=2.94 g/L, hit_rate(+-1sigma=7.49)=96.4%\n"
        )
        m = eb.parse_egmof_stdout_metrics(out)
        self.assertAlmostEqual(m["total_gen_sec"], 7.41)
        self.assertEqual(m["passed"], 55)
        self.assertEqual(m["total"], 64)
        self.assertAlmostEqual(m["hit_rate_pct"], 96.4)
        self.assertAlmostEqual(m["pred_mean"], 24.32)


class ExtractionTests(unittest.TestCase):
    def test_dedup_and_provenance(self):
        rows = [
            {"filename": "pcu+N101+E1", "wmse": 0.3, "pred_value": 20.0},
            {"filename": "pcu+N102+E1", "wmse": 0.1, "pred_value": 25.0},
            "tbo+N10+N100+E0",
        ]
        res = eb.extract_organic_linkers(rows, cap_fn=stub_cap, decode_fn=stub_decode)
        self.assertEqual(res["summary"]["unique_linkers"], 2)
        e1 = next(l for l in res["linkers"] if l["linker_id"] == "E1")
        self.assertEqual(e1["mof_count"], 2)
        self.assertAlmostEqual(e1["best_wmse"], 0.1)
        self.assertEqual(e1["source_mofs"][0]["filename"], "pcu+N102+E1")
        self.assertAlmostEqual(e1["mean_pred_value"], 22.5)

    def test_no_dedup_keeps_each_occurrence(self):
        rows = ["pcu+N101+E1", "pcu+N102+E1"]
        res = eb.extract_organic_linkers(rows, deduplicate=False, cap_fn=stub_cap, decode_fn=stub_decode)
        self.assertEqual(res["summary"]["unique_linkers"], 2)

    def test_novel_ids_and_inspect_hook(self):
        res = eb.extract_organic_linkers(
            eb.DEMO_EGMOF_MOFS,
            cap_fn=stub_cap,
            decode_fn=stub_decode,
            inspect_fn=lambda smi, name: {"eligible": True},
        )
        ids = [l["linker_id"] for l in res["linkers"]]
        self.assertIn("Novel_N1", ids)
        self.assertEqual(res["summary"]["zao_eligible_count"], res["summary"]["unique_linkers"])

    def test_bad_capping_mode(self):
        with self.assertRaises(ValueError):
            eb.extract_organic_linkers(["pcu+N101+E1"], capping_mode="oh")


class ConfigAndDiscoveryTests(unittest.TestCase):
    def test_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            self.assertEqual(eb.load_egmof_config(ws)["egmof_rs_bin"], "")
            eb.save_egmof_config(ws, {"egmof_rs_bin": " /x/egmof-rs ", "junk": "y"})
            cfg = eb.load_egmof_config(ws)
            self.assertEqual(cfg["egmof_rs_bin"], "/x/egmof-rs")
            self.assertNotIn("junk", cfg)

    @unittest.skipIf(os.name == "nt", "shell-script mock executable is POSIX-only")
    def test_detect_with_mock_binary_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            fake = ws / "egmof-rs"
            fake.write_text("#!/bin/sh\necho egmof-rs 9.9.9\n", encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            models = ws / "models"
            models.mkdir()
            for name in eb.REQUIRED_ONNX_FILES:
                (models / name).write_text("x", encoding="utf-8")
            env = eb.detect_egmof_environment(ws, config={"egmof_rs_bin": str(fake), "models_dir": str(models)})
            self.assertTrue(env["binary_found"])
            self.assertEqual(env["binary_version"], "egmof-rs 9.9.9")
            self.assertTrue(env["models_ready"])
            self.assertFalse(env["has_rf_model"])
            self.assertEqual(env["catalog_organic_count"], 248)

    def test_detect_reports_missing_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            models = ws / "models"
            models.mkdir()
            (models / "metadata.json").write_text("{}", encoding="utf-8")
            env = eb.detect_egmof_environment(ws, config={"models_dir": str(models)}, probe_binary=False)
            if env["models_dir"] == str(models.resolve()):
                self.assertFalse(env["models_ready"])
                self.assertIn("prop2desc_unet.onnx", env["missing_model_files"])


@unittest.skipUnless(HAS_CHEM, "RDKit + SELFIES not installed")
class ChemistryTests(unittest.TestCase):
    def test_trimesic_acid_from_n10(self):
        cat = eb.load_bb_catalog()
        res = eb.cap_lr_smiles(cat["organic_bbs"]["N10"]["smiles_lr"], "auto")
        self.assertEqual(res["capped_smiles"], "O=C(O)c1cc(C(=O)O)cc(C(=O)O)c1")
        self.assertEqual(res["caps_applied"], "3× -COOH")

    def test_amine_linker_auto_uses_h(self):
        cat = eb.load_bb_catalog()
        res = eb.cap_lr_smiles(cat["organic_bbs"]["E101"]["smiles_lr"], "auto")
        self.assertEqual(res["capped_smiles"], "NCCCCCCN")
        self.assertEqual(res["caps_applied"], "2× -H")

    def test_all_modes_on_samples(self):
        cat = eb.load_bb_catalog()
        for bb in ("N10", "E10", "E101", "E110"):
            for mode in eb.CAPPING_MODES:
                res = eb.cap_lr_smiles(cat["organic_bbs"][bb]["smiles_lr"], mode)
                self.assertNotIn("Lr", res["capped_smiles"], f"{bb}/{mode}")

    def test_all_catalog_bbs_cap_cleanly(self):
        cat = eb.load_bb_catalog()
        for bb_id, info in cat["organic_bbs"].items():
            for mode in ("auto", "h"):
                res = eb.cap_lr_smiles(info["smiles_lr"], mode)
                self.assertEqual(res["cn"], info["cn"], f"{bb_id}/{mode}")

    def test_demo_extraction_end_to_end(self):
        res = eb.extract_organic_linkers(eb.DEMO_EGMOF_MOFS, capping_mode="auto")
        self.assertEqual(res["summary"]["known_linkers"], 9)
        self.assertEqual(res["summary"]["novel_linkers"], 3)
        self.assertEqual(res["summary"]["error_count"], 0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            eb.cap_lr_smiles("c1ccccc1", "auto")
        with self.assertRaises(ValueError):
            eb.cap_lr_smiles("[Lr]c1ccccc1", "nitro")


if __name__ == "__main__":
    unittest.main()
