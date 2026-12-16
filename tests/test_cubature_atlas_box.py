"""Regression tests for the box (interval, square, cube) basis and moment residual of code/cubature_atlas.py."""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import cubature_atlas as C


def naive_raw(name, n, X):
    """the products of one-dimensional Legendre polynomials, one basis function at a time"""
    idx = C.indices(name, n)
    L = [C.legendre(n, X[:, c]) for c in range(X.shape[1])]
    return np.stack([np.prod([L[c][t[c]] for c in range(len(t))], axis=0) for t in idx], 1)


class BoxBasisTests(unittest.TestCase):
    def test_raw_equals_one_function_at_a_time(self):
        rng = np.random.default_rng(3)
        for name, d in (("interval", 1), ("square", 2), ("cube", 3)):
            X = rng.uniform(-1.1, 1.1, (41, d))
            self.assertTrue(np.array_equal(C.raw(name, 9, X), naive_raw(name, 9, X)))
            Xc = X + 1e-30j * rng.uniform(0, 1, X.shape)
            np.testing.assert_allclose(C.raw(name, 9, Xc), naive_raw(name, 9, Xc), rtol=1e-14, atol=0)

    def test_factorised_scale_and_targets_equal_the_grid_sums(self):
        for name, n in (("interval", 17), ("square", 14), ("cube", 9)):
            fast = C.Basis(name, n, check_ortho=False)
            slow = C.Basis(name, n, check_ortho=True)
            np.testing.assert_allclose(fast.scale, slow.scale, rtol=1e-13, atol=0)
            np.testing.assert_allclose(fast.T, slow.T, rtol=1e-12, atol=1e-14)
            self.assertLess(slow.ortho, 1e-12)

    def test_matrix_product_residual_equals_the_basis_matrix_residual(self):
        # more than 8,000,000 entries of the points x basis matrix, so residual() takes the matrix-product path
        rng = np.random.default_rng(5)
        for name, d, n, N in (("cube", 3, 10, 30000), ("square", 2, 40, 10000)):
            B = C.Basis(name, n, check_ortho=False)
            self.assertGreater(N * len(B.idx), 8_000_000)
            X = rng.uniform(-1, 1, (N, d))
            W = rng.uniform(0, 1, N)
            W *= 2.0 ** d / W.sum()
            expect = B(X).T @ W - B.T
            np.testing.assert_allclose(C.residual(B, X, W), expect, atol=1e-11, rtol=0)


if __name__ == "__main__":
    unittest.main()
