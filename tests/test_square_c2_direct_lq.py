"""Small deterministic tests of the square antipodal search kernels."""
from pathlib import Path
from unittest.mock import patch
import sys
import tempfile
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import square_c2_direct_lq as direct
import square_c2_matrix_free_row as free


class SquareC2Test(unittest.TestCase):
    def test_jacobian_and_adjoint(self):
        rng = np.random.default_rng(42)
        n = 18
        p = np.r_[rng.uniform(.1, 3, 2*n), np.log(rng.uniform(.05, .4, n))]
        system = free.System(13, "mass")
        with patch.object(direct, "available", return_value=8_000_000_000):
            residual, A, inv, row = direct.dense(system, p, chunk=4)
        residual2, inv2, mv, rmv, diag = system.linearize(p)
        np.testing.assert_array_equal(residual, residual2)
        np.testing.assert_array_equal(inv, inv2)
        z = rng.normal(size=len(p))
        y = rng.normal(size=len(residual))
        np.testing.assert_allclose(A @ z, row*mv(z), atol=1e-12)
        np.testing.assert_allclose(A.T @ y, rmv(row*y), atol=1e-12)
        numeric = approx_derivative(system.residual, p, method="3-point")
        np.testing.assert_allclose(A, row[:, None]*numeric*inv, atol=1e-7, rtol=1e-7)

    def test_exact_low_degree_repair(self):
        # The tensor two-point Gaussian rule has four nodes in two antipodal pairs.
        # Perturb one representative and the two positive weights.
        a = 1/np.sqrt(3)
        xy = np.array([[a+.01, a], [a, -a-.01]])
        p = np.r_[np.arccos(xy[:, 0]), np.arccos(xy[:, 1]), np.log([.99, 1.01])]
        system = free.System(3, "mass")
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(direct, "available", return_value=8_000_000_000):
                q, residual = direct.solve(system, p, Path(directory), iters=8, chunk=2)
            self.assertTrue((Path(directory)/"checkpoint.npy").is_file())
        self.assertLess(max(abs(residual)), 1e-13)
        self.assertTrue(np.all(np.exp(q[4:]) > 0))
        self.assertTrue(np.all(abs(np.cos(q[:4])) < 1))


if __name__ == "__main__":
    unittest.main()
