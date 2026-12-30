"""Numerical family checks for actual (not merely near-boundary) S3 traces."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"code")]
import boundary_check as bc
import build_atlas as atlas
from hyperball_sbp import construct


class HyperballSBPTests(unittest.TestCase):
    def test_exact_volume_and_positive_boundary_trace(self):
        for degree, count in [(1, 8), (3, 9), (5, 40), (7, 73)]:
            X, W = construct(degree)
            self.assertEqual(len(X), count)
            self.assertLess(atlas.moment_residual("hyperball", degree, X, W), atlas.RES_TOL)
            self.assertTrue(bc.is_boundary_collocated("hyperball", X, W, degree, "full"))
            self.assertIsNone(bc.is_recursive("hyperball", X, W, degree, "full"))

    def test_sphere3_trace_degree_and_geometry(self):
        X, W = construct(3)
        trace = X[:-1]
        self.assertTrue(bc.has_positive_rule(trace, "sphere3", 3, 3))
        self.assertFalse(bc.has_positive_rule(trace, "sphere3", 3, 5))
        self.assertFalse(bc.has_positive_rule(trace[:-1], "sphere3", 3, 3))
        self.assertFalse(bc.has_positive_rule(.999 * trace, "sphere3", 3, 3))
        self.assertFalse(bc.is_boundary_collocated("hyperball", .999 * X, W, 3, "full"))
        self.assertFalse(bc.is_boundary_collocated("hyperball", X, W, 3, "none"))
        W[0] = -1
        self.assertFalse(bc.is_boundary_collocated("hyperball", X, W, 3, "full"))

    def test_hopf_basis_rank_and_moments(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(500, 4))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        for degree in (1, 3, 5, 7):
            A = bc._sphere3_basis(degree, X)
            dim = (degree+1)*(degree+2)*(2*degree+3)//6
            self.assertEqual(len(A), dim)
            self.assertEqual(np.linalg.matrix_rank(A), dim)


if __name__ == "__main__":
    unittest.main()
