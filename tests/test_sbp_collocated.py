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


class StoredFacetReuseTests(unittest.TestCase):
    def test_tetra_recursive_uses_exact_required_face_degree_without_face_search(self):
        xy = np.array([[0., 0.], [1., 0.], [0., 1.], [0.5, 0.], [0., 0.5], [0.5, 0.5],
                       [1/3, 1/3]])
        # Ordinary solver path, no lattice flag. A mocked failed volume fit exposes the fixed face.
        with patch.multiple(sbp, GREEDY_RATIO=None, TETRA_LATTICE=None), \
             patch.object(sbp, "_repo_facet_rule", return_value=(xy, "stored-face.json")) as stored, \
             patch.object(sbp, "find_compact_tetra_face_rule") as fresh, \
             patch.object(sbp, "solve_collocated", return_value=None) as fit:
            with self.assertRaisesRegex(RuntimeError, "no tetra rule found"):
                sbp.generate_rule("tetra", 19, facet="recursive")
        stored.assert_called_once_with("triangle", 20, True)
        fresh.assert_not_called()
        domain, degree, fixed = fit.call_args.args
        self.assertEqual((domain, degree), ("tetra", 19))
        all_bary = np.vstack([sbp._expand_simplex_orbit(rep) for rep, _ in fixed])
        face_xy = all_bary[abs(all_bary[:, 0]) < 1e-14, 1:3]
        self.assertEqual(len(face_xy), len(xy))
        for point in xy:
            self.assertLess(float(np.max(abs(face_xy - point), axis=1).min()), 1e-14)

    def test_cube_recursive_uses_stored_square_without_face_search(self):
        face = np.array([[a, b] for a in (-1., 0., 1.) for b in (-1., 0., 1.)])
        with patch.multiple(sbp, LATTICE_START=0.0), \
             patch.object(sbp, "_repo_facet_rule", return_value=(face, "stored-face.json")) as stored, \
             patch.object(sbp, "solve_collocated", return_value=None) as fit:
            with self.assertRaisesRegex(RuntimeError, "no cube rule found"):
                sbp.generate_rule("cube", 23, facet="recursive")
        stored.assert_called_once_with("square", 23, True)
        self.assertEqual(fit.call_count, 1)
        domain, degree, fixed = fit.call_args.args
        self.assertEqual((domain, degree), ("cube", 23))
        all_xyz = np.vstack([sbp._expand_box_orbit(rep) for rep, _ in fixed])
        face_xy = all_xyz[abs(all_xyz[:, 0] - 1) < 1e-14, 1:]
        self.assertEqual(len(face_xy), len(face))
        for point in face:
            self.assertLess(float(np.max(abs(face_xy - point), axis=1).min()), 1e-14)

    def test_stored_recursive_face_requires_matching_proof_and_corners(self):
        from rule_io import content_sha
        # A tensor-product Lobatto degree-3 square with strictly positive weights.
        x, w = sbp.gauss_lobatto_1d(3)
        nodes = [[a, b, wa * wb] for a, wa in zip(x, w) for b, wb in zip(x, w)]
        base = dict(id="CA-C2-03-9-PI-SBP", family="boundary_collocated", domain="square", dimension=2,
                    degree=3, points=9, quality="PI", symmetry="full", status="proven", nodes=nodes)
        with tempfile.TemporaryDirectory() as tmp, patch.object(sbp, "ROOT", Path(tmp)):
            folder = Path(tmp) / "rules" / base["family"] / "square"
            folder.mkdir(parents=True)
            path = folder / (base["id"] + ".json")
            path.write_text(json.dumps(base), encoding="utf8")
            proof = path.with_suffix(".proof")
            self.assertIsNone(sbp._repo_facet_rule("square", 3, True))
            proof.write_text(json.dumps(dict(sha="wrong", ok_stored=True, ok_exist=True,
                                             exist=dict(quality_proved="PI"))), encoding="utf8")
            self.assertIsNone(sbp._repo_facet_rule("square", 3, True))
            proof.write_text(json.dumps(dict(sha=content_sha(path.read_text()), ok_stored=True, ok_exist=True,
                                             exist=dict(quality_proved="PI"))), encoding="utf8")
            selected = sbp._repo_facet_rule("square", 3, True)
            self.assertIsNotNone(selected)
            np.testing.assert_array_equal(selected[0], np.array(nodes)[:, :2])
            with patch.object(sbp.boundary_check, "has_corners", return_value=False):
                self.assertIsNone(sbp._repo_facet_rule("square", 3, True))

    def test_driver_distinguishes_nonconvergence_from_unexpected_errors(self):
        import contextlib
        import io
        import subprocess
        from types import SimpleNamespace
        import family_search

        with tempfile.TemporaryDirectory() as tmp:
            search = family_search.Search.__new__(family_search.Search)
            search.tmp = Path(tmp)
            search.calls = 0
            search.args = SimpleNamespace(timeout=2)
            search.family = "boundary_collocated_recursive"
            search.quality = "PI"  # Set by Search.__init__ for this family.
            search.dom = "square"
            search.n = 23
            for error in ("RuntimeError: no square rule found for degree 23 (facet=lgl)",
                          "RuntimeError: failed to construct degree-24 triangle face rule",
                          "ValueError: unexpected internal error"):
                stderr = io.StringIO()
                output = "Traceback (most recent call last):\n" + error + "\n"
                with patch.object(family_search.subprocess, "run", return_value=subprocess.CompletedProcess(
                        [], 1, "", output)), contextlib.redirect_stderr(stderr):
                    search.run("sbp_collocated.py", "square", "--degree", 23)
                self.assertIn(error.removeprefix("RuntimeError: "), stderr.getvalue())
                self.assertEqual("Traceback" in stderr.getvalue(), error.startswith("ValueError"))
