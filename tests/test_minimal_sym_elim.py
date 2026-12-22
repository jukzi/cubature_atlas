"""Unit tests for full-symmetry orbit removal in code/minimal_sym_elim.py."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import atlas_symmetry as asym
import build_atlas
import minimal_sym_elim as mse
from rule_io import load_rule


class MinimalSymElimTests(unittest.TestCase):
    def _run_case(self, rel_path, expected_max_points, extra_args=()):
        src = ROOT / rel_path
        with tempfile.TemporaryDirectory() as tmp:
            rc = mse.main([str(src), "--out", tmp, "--quiet"] + list(extra_args))
            self.assertEqual(rc, 0)
            out_files = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(out_files), 1)
            rule = load_rule(out_files[0])
            self.assertEqual(rule["family"], "minimal_fully_symmetric")
            self.assertEqual(rule["quality"], "PI")
            self.assertEqual(rule["symmetry"], "full")
            self.assertLessEqual(rule["points"], expected_max_points)
            self.assertIn("reproduce", rule)
            self.assertEqual(rule["reproduce"]["script"], "code/minimal_sym_elim.py")
            start_rule = load_rule(src)
            old_method = (start_rule.get("method") or "").strip()
            if old_method:
                self.assertTrue(rule["method"].endswith(old_method))
            old_repro = start_rule.get("reproduce")
            if isinstance(old_repro, dict) and old_repro.get("command"):
                self.assertTrue(
                    rule["reproduce"]["command"].startswith(old_repro["command"].strip() + " && ")
                )
            # Validate via build_atlas numerical checks and symmetry detector.
            raw = json.loads(out_files[0].read_text(encoding="utf8"))
            unpacked = build_atlas.unpack_rule(raw)
            unpacked["_path"] = str(out_files[0])
            errs = build_atlas._check_rule_data(
                "minimal_fully_symmetric",
                "MSYM",
                "PI",
                rule["domain"],
                unpacked,
                out_files[0].name,
                require_proof=False,
            )
            self.assertEqual(errs, [])
            self.assertEqual(asym.rule_symmetry_key(unpacked), "full")

    def test_reduces_cube_degree_7(self):
        self._run_case("rules/fully_symmetric/cube/CA-C3-07-35-PI-SYM.json", 34)

    def test_reduces_triangle_degree_13(self):
        self._run_case("rules/fully_symmetric/triangle/CA-T2-13-45-PI-SYM.json", 39)

    def test_reduces_square_degree_15(self):
        self._run_case("rules/fully_symmetric/square/CA-C2-15-60-PI-SYM.json", 56)

    def test_reduces_tetra_degree_9(self):
        self._run_case("rules/fully_symmetric/tetra/CA-T3-09-84-PI-SYM.json", 72)

    def test_demote_and_center_swap_square_degree_9(self):
        self._run_case(
            "rules/fully_symmetric/square/CA-C2-09-24-PI-SYM.json",
            20,
            ("--moves", "all", "--order", "yield"),
        )

    def test_demote_and_center_swap_tetra_degree_7(self):
        self._run_case(
            "rules/fully_symmetric/tetra/CA-T3-07-48-PI-SYM.json",
            35,
            ("--moves", "all", "--order", "yield"),
        )

    def test_demote_and_center_swap_square_degree_15(self):
        self._run_case(
            "rules/fully_symmetric/square/CA-C2-15-60-PI-SYM.json",
            48,
            ("--moves", "all", "--order", "yield"),
        )

    def test_demote_triangle_degree_11(self):
        self._run_case(
            "rules/fully_symmetric/triangle/CA-T2-11-33-PI-SYM.json",
            30,
            ("--moves", "all", "--order", "yield"),
        )


if __name__ == "__main__":
    unittest.main()
