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

    def test_reinsert_outer_helpers_and_cli(self):
        import numpy as np

        rng = np.random.default_rng(7)
        gt, sb = mse.build_basis_and_group("square", 9)
        src = load_rule(ROOT / "rules/fully_symmetric/square/CA-C2-09-24-PI-SYM.json")
        nodes = np.asarray(src["nodes"], dtype=float)
        weights = np.asarray(src["weights"], dtype=float) / 4.0
        orbits = mse.cluster_weighted_orbits(nodes, weights, gt, tol=1e-6)
        # Push one 4-orbit outside the square and verify reinsertion recovers an interior orbit.
        four_idx = next(i for i, o in enumerate(orbits) if o.size == 4)
        outer_orbit = orbits[four_idx]
        xi_in = mse.sample_interior_in_subspace("square", sb.base_basis, outer_orbit, rng, min_margin=0.05)
        proj = outer_orbit.subspace_origin + outer_orbit.subspace_basis @ xi_in
        self.assertGreaterEqual(mse.point_boundary_distance(sb.base_basis, proj), 0.05)
        alt = mse.sample_alternative_stratum_orbit("square", sb.base_basis, gt, outer_orbit, rng, min_margin=0.05)
        self.assertIsNotNone(alt)
        self.assertEqual(alt.size, 4)
        self.assertEqual(alt.spatial_dof, 1)
        self.assertGreaterEqual(mse.point_boundary_distance(sb.base_basis, alt.representative_point()), 0.05)
        # Verify CLI --reinsert-outer runs cleanly and emits --reinsert-outer in reproduce.command.
        with tempfile.TemporaryDirectory() as tmp:
            rc = mse.main([
                str(ROOT / "rules/fully_symmetric/cube/CA-C3-07-35-PI-SYM.json"),
                "--out",
                tmp,
                "--moves",
                "all",
                "--reinsert-outer",
                "3",
                "--seed",
                "1",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            rule = load_rule(next(Path(tmp).glob("*.json")))
            self.assertIn("--reinsert-outer 3", rule["reproduce"]["command"])

    def test_start_gauss_square_degree_9(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = mse.main([
                "--start-gauss",
                "square",
                "--degree",
                "9",
                "--out",
                tmp,
                "--moves",
                "all",
                "--order",
                "yield",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            out_file = next(Path(tmp).glob("*.json"))
            rule = load_rule(out_file)
            self.assertEqual(rule["domain"], "square")
            self.assertEqual(rule["degree"], 9)
            self.assertLessEqual(rule["points"], 20)
            self.assertIn("--start-gauss square --degree 9", rule["reproduce"]["command"])
            raw = json.loads(out_file.read_text(encoding="utf8"))
            unpacked = build_atlas.unpack_rule(raw)
            unpacked["_path"] = str(out_file)
            errs = build_atlas._check_rule_data(
                "minimal_fully_symmetric", "MSYM", "PI", "square", unpacked, out_file.name, require_proof=False
            )
            self.assertEqual(errs, [])
            self.assertEqual(asym.rule_symmetry_key(unpacked), "full")


if __name__ == "__main__":
    unittest.main()
