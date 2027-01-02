"""Numerical smoke checks for strict symmetric interpolatory cubature."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))
import add_interpolation as interp
import build_atlas as atlas
from symmetric_interpolation_search import search


class SymmetricInterpolationSearch(unittest.TestCase):
    def assert_rule(self, domain, degree, result):
        self.assertIsNotNone(result)
        condition, x, w = result
        self.assertEqual(len(x), interp.space_dimension(domain, degree))
        self.assertGreater(float(w.min()), 0)
        self.assertGreaterEqual(atlas.margin(domain, x), 0)
        self.assertTrue(atlas.best_symmetric_rule(dict(domain=domain, nodes=x, weights=w)))
        self.assertLessEqual(atlas.moment_residual(domain, degree, x, w), atlas.RES_TOL)
        matrix = interp.evaluation_matrix(domain, degree, x)
        self.assertEqual(np.linalg.matrix_rank(matrix), len(x))
        self.assertGreaterEqual(condition, 1)

    def test_triangle_2(self):
        self.assert_rule("triangle", 2, search("triangle", 2, seed=41, seconds=4, tries=3))

    def test_tetrahedron_2(self):
        self.assert_rule("tetra", 2, search("tetra", 2, seed=41, seconds=4, tries=3))

    def test_cone_and_prism(self):
        self.assert_rule("cone", 1, search("cone", 1))
        self.assert_rule("prism", 2, search("prism", 2))
        self.assertIsNone(search("prism", 1))


if __name__ == "__main__":
    unittest.main()
