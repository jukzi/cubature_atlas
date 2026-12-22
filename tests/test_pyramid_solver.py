"""Integration checks for pyramid starts, moment targets and minimization."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))
import build_atlas
import cubature_atlas as atlas
import cubature_generic as generic
import minimize_l2 as l2


class PyramidSolverTests(unittest.TestCase):
    def test_boundary_penalty(self):
        basis = generic.PyramidBasis(3, 3)
        x = np.array([[.7, -.8, .4], [.2, .2, -.1]])
        values, grad, hess = basis.boundary_exponential_penalty(x, 0, .2)
        value, g = l2.penalty("pyramid", x, .2)
        self.assertAlmostEqual(values.sum(), value)
        np.testing.assert_allclose(grad, g)
        self.assertAlmostEqual(basis.boundary_distance(x), -.2)
        for i, d in enumerate(np.eye(3)*1e-6):
            vp, gp = l2.penalty("pyramid", x+d, .2)
            vm, gm = l2.penalty("pyramid", x-d, .2)
            self.assertAlmostEqual((vp-vm)/2e-6, grad[:, i].sum(), places=6)
            np.testing.assert_allclose((gp-gm)/2e-6, hess[:, i], atol=1e-7)

    def test_generic_and_minimizer_bases(self):
        with self.assertRaises(ValueError):
            generic.PyramidBasis(2, 1)
        basis = generic.PyramidBasis(3, 5)
        x, w = atlas.reference_rule("pyramid", 6)
        self.assertLess(atlas.Basis("pyramid", 5).ortho, 1e-12)
        _, reduced = generic.prepare_symmetry(basis, "full")
        self.assertEqual(reduced.num_basis, 14)
        self.assertEqual(reduced.group_order, 8)
        self.assertTrue(all(g.linear[2, 2] == 1 for g in reduced.group_transforms))
        self.assertAlmostEqual(w.sum(), basis.volume)
        np.testing.assert_allclose(basis.evaluate_values(x) @ (w/basis.volume),
                                   basis.exact_moments, atol=1e-13)
        np.testing.assert_allclose(reduced.evaluate_values(x) @ (w/basis.volume),
                                   reduced.exact_moments, atol=1e-13)
        self.assertEqual(len(l2.domain_symmetries("pyramid")), 8)

    def test_solver_and_minimization(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rule.json"
            for symmetry, count in [("none", 4), ("full", 5)]:
                subprocess.run([sys.executable, "code/cubature_generic.py", "--domain", "pyramid",
                                "--dim", "3", "--degree", "2", "--points", str(count),
                                "--symmetry", symmetry, "--out", str(out)], cwd=ROOT, check=True,
                               stdout=subprocess.PIPE)
                rule = json.loads(out.read_text())
                self.assertTrue(rule["id"].startswith(f"CA-P3-02-{count}-PI"))
                nodes = np.array(rule["nodes"])
                x, w = nodes[:, :3], nodes[:, 3]
                self.assertLess(build_atlas.moment_residual("pyramid", 2, x, w), 1e-12)
            x1, w1, _, _, order, _ = l2.minimise("pyramid", 2, x, w, True, max_iter=60)
            self.assertEqual(order, 8)
            self.assertLess(w1 @ w1, w @ w)
            self.assertGreater(l2.inside_margin("pyramid", x1), 0)
            self.assertLess(build_atlas.moment_residual("pyramid", 2, x1, w1), 1e-12)
