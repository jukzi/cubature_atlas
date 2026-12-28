"""Unit tests for code/sbp_collocated.py."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import atlas_symmetry
import build_atlas
import sbp_collocated as sbp
from rule_io import unpack_rule


class SbpCollocatedTests(unittest.TestCase):
    def test_gauss_lobatto_1d_exactness_and_endpoints(self):
        for m in (2, 3, 4, 6, 9):
            deg = 2 * m - 3
            x, w = sbp.gauss_lobatto_1d(m)
            self.assertEqual(len(x), m)
            self.assertEqual(len(w), m)
            self.assertEqual(x[0], -1.0)
            self.assertEqual(x[-1], 1.0)
            self.assertTrue(np.all(w > 0.0))
            self.assertLess(np.max(np.abs(x + x[::-1])), 1e-15)
            self.assertLess(np.max(np.abs(w - w[::-1])), 1e-15)
            res = sbp.monomial_residual("interval", deg, x[:, None], w)
            self.assertLess(res, 1e-14)

    def test_collocated_problem_jacobian_matches_finite_differences(self):
        cases = [
            ("square", 5, sbp.build_square_boundary_orbits(5, "lgl"), ["center", "diag", "gen"]),
            ("cube", 3, sbp.build_cube_boundary_orbits(3, "lgl"), ["center", "axis", "diag3"]),
            ("triangle", 4, sbp.build_triangle_boundary_orbits(4, "sbp-lgl"), ["center", "sym3", "gen6"]),
            ("tetra", 3, sbp.build_tetra_boundary_orbits_from_face(
                np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
            ), ["center", "sym4", "sym6"]),
        ]
        rng = np.random.default_rng(42)
        eps = 1e-7
        for dom, deg, fixed, free in cases:
            prob = sbp.CollocatedProblem(dom, deg, fixed, free)
            theta = rng.normal(0.0, 0.5, size=prob.n_params)
            theta[:prob.n_orbits] = rng.uniform(0.3, 1.0, size=prob.n_orbits)
            _, jac = prob.residual_and_jacobian(theta)
            fd = np.zeros_like(jac)
            for j in range(prob.n_params):
                step = np.zeros(prob.n_params)
                step[j] = eps
                r_plus = prob.residual_only(theta + step)
                r_minus = prob.residual_only(theta - step)
                fd[:, j] = (r_plus - r_minus) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(jac - fd))), 1e-6, msg=dom)

    def test_generate_rule_across_all_domains_passes_atlas_checks(self):
        specs = [
            ("interval", 5, "lgl", False),
            ("square", 5, "lgl", False),
            ("square", 3, "lgl", True),
            ("cube", 3, "lgl", False),
            ("triangle", 4, "sbp-lgl", False),
            ("tetra", 2, "sbp-lgl", False),
        ]
        for dom, deg, facet, tensor in specs:
            rec = sbp.generate_rule(dom, deg, facet=facet, tensor=tensor, seed=0, starts=12)
            self.assertEqual(rec["family"], "boundary_collocated")
            self.assertEqual(rec["quality"], "PI")
            self.assertEqual(rec["domain"], dom)
            self.assertEqual(rec["degree"], deg)
            self.assertEqual(rec["reproduce"]["script"], "code/sbp_collocated.py")
            self.assertIn("command", rec["reproduce"])
            self.assertEqual(atlas_symmetry.rule_symmetry_key(rec), "full")
            nodes = np.array(rec["nodes"], dtype=float)
            weights = np.array(rec["weights"], dtype=float)
            self.assertLessEqual(sbp.boundary_margin(dom, nodes), build_atlas.INSIDE_TOL)
            self.assertGreaterEqual(sbp.boundary_margin(dom, nodes), -build_atlas.INSIDE_TOL)
            self.assertGreater(float(np.min(weights)), 0.0)
            self.assertLess(sbp.monomial_residual(dom, deg, nodes, weights), 1e-13)
            rec_check = dict(rec, _path=rec["id"] + ".json")
            errs = build_atlas._check_rule_data(
                "boundary_collocated", "SBP", "PI", dom, rec_check, rec["id"] + ".json", require_proof=False
            )
            self.assertEqual(errs, [], msg="%s deg %d: %s" % (dom, deg, errs))

    def test_cli_is_deterministic_and_writes_valid_rule_json(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            argv_base = ["triangle", "--degree", "3", "--facet", "sbp-lgl", "--seed", "7", "--starts", "8"]
            rc1 = sbp.main(argv_base + ["--out", tmp1])
            rc2 = sbp.main(argv_base + ["--out", tmp2])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            files1 = list(Path(tmp1).glob("*.json"))
            files2 = list(Path(tmp2).glob("*.json"))
            self.assertEqual(len(files1), 1)
            self.assertEqual([p.name for p in files1], [p.name for p in files2])
            text1 = files1[0].read_text(encoding="utf8")
            text2 = files2[0].read_text(encoding="utf8")
            self.assertEqual(text1, text2)
            rule = unpack_rule(json.loads(text1))
            self.assertEqual(rule["symmetry"], "full")
            self.assertEqual(rule["reproduce"]["seed"], 7)
            self.assertIn("--seed 7", rule["reproduce"]["command"])


if __name__ == "__main__":
    unittest.main()


class LatticeStartOptionTests(unittest.TestCase):
    def test_lattice_start_flag_and_fraction(self):
        flag = sbp.parse_args(["triangle", "--degree", "9", "--lattice-start", "--out", "x"])
        self.assertEqual(flag.lattice_start, 1.0)
        frac = sbp.parse_args(["cube", "--degree", "9", "--lattice-start", "1.3", "--out", "x"])
        self.assertEqual(frac.lattice_start, 1.3)
        off = sbp.parse_args(["cube", "--degree", "9", "--out", "x"])
        self.assertEqual(off.lattice_start, 0.0)

    def test_lattice_start_survives_interrupted_orbit_removal(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            sbp, TETRA_LATTICE=None, WEIGHT_FLOOR=0, ELIMINATE=False
        ):
            with patch.object(sbp, "_eliminate_orbits", side_effect=TimeoutError):
                with self.assertRaises(TimeoutError):
                    sbp.main(["tetra", "--degree", "5", "--tetra-lattice", "2",
                              "--weight-floor", "0.01", "--eliminate", "--save-start", "--out", tmp])
            path, = Path(tmp).glob("CA-*.json")
            rule = json.loads(path.read_text())
            self.assertEqual(rule["degree"], 5)
            self.assertLess(rule["residual_reported"], 1e-12)

    def test_main_starts_for_triangle_and_cube(self):
        saved = (sbp.LATTICE_START, sbp.BIG_START, sbp.FAST_ELIMINATE, sbp.TARGETED_START)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(sbp.main(["triangle", "--degree", "5", "--facet", "sbp-lgl", "--lattice-start",
                                           "--fast-eliminate", "--out", tmp]), 0)
                self.assertEqual(sbp.main(["cube", "--degree", "3", "--facet", "face", "--lattice-start", "1",
                                           "--out", tmp]), 0)
        finally:
            sbp.LATTICE_START, sbp.BIG_START, sbp.FAST_ELIMINATE, sbp.TARGETED_START = saved
