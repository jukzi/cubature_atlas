"""The tetrahedron basis of code/cubature_atlas.py: numba kernel and vectorised numpy fallback give the numbers of the original loop over the basis functions."""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import cubature_atlas as C


class TetraRawTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.X = rng.dirichlet([1.0] * 4, 60)[:, 1:]
        self.Xc = self.X.astype(complex)
        self.Xc[:, 1] += 1e-30j * rng.uniform(0.5, 1.5, 60)

    def _check(self, impl, n):
        idx = C.indices("tetra", n)
        for X in (self.X, self.Xc):
            ref = C._tetra_raw_reference(n, X[:, 0], X[:, 1], X[:, 2], idx)
            out = impl(n, X[:, 0], X[:, 1], X[:, 2], idx)
            self.assertEqual(out.shape, ref.shape)
            # real part bitwise; the imaginary part (complex step) up to rounding of the last bits
            self.assertTrue(np.array_equal(out.real, ref.real))
            if np.iscomplexobj(ref):
                np.testing.assert_allclose(out.imag, ref.imag, rtol=0, atol=1e-13 * np.abs(ref.imag).max())

    def test_vectorized_equals_reference(self):
        for n in (1, 2, 6, 13):
            self._check(C._tetra_raw_vectorized, n)

    def test_dispatch_equals_reference(self):
        for n in (1, 2, 6, 13):
            self._check(C._tetra_raw, n)

    def test_raw_tetra_goes_through_the_dispatch(self):
        n = 6
        idx = C.indices("tetra", n)
        ref = C._tetra_raw_reference(n, self.X[:, 0], self.X[:, 1], self.X[:, 2], idx)
        self.assertTrue(np.array_equal(C.raw("tetra", n, self.X), ref))


if __name__ == "__main__":
    unittest.main()
