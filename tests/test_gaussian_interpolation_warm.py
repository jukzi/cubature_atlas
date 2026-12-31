"""Small deterministic tests of the support reduction's positivity and rank."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.linalg import solve
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from gaussian_interpolation_warm import reduce


class GaussianInterpolationWarmTest(unittest.TestCase):
    def test_positive_pivots_preserve_moments(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(11, 2))
        A = np.vstack((np.ones(len(X)), X.T,
                       X[:, 0]**2, X[:, 1]**2, X[:, 0]*X[:, 1]))
        w = rng.uniform(.2, 1., size=len(X))
        w /= w.sum()
        ids = reduce(A, w, rng)
        self.assertEqual(len(ids), A.shape[0])
        self.assertEqual(len(np.unique(ids)), A.shape[0])
        fit = solve(A[:, ids], A @ w)
        self.assertGreater(float(fit.min()), 0)
        np.testing.assert_allclose(A[:, ids] @ fit, A @ w, atol=1e-14)

    def test_rank_deficient_returns_none(self):
        X = np.arange(8, dtype=float)
        A = np.vstack((np.ones(len(X)), X, 2*X))
        self.assertIsNone(reduce(A, np.full(len(X), .125), np.random.default_rng(42)))


if __name__ == "__main__":
    unittest.main()
