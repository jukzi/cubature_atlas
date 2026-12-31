"""Regression tests for the normalized Gaussian moment solver."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import roots_hermite

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import gaussian_search as gs


class GaussianSearchTests(unittest.TestCase):
    def test_exact_product(self):
        for d in (2, 3, 4):
            x1, w1 = roots_hermite(3)
            x = np.asarray(np.meshgrid(*([x1] * d))).reshape(d, -1).T
            w = np.prod(np.asarray(np.meshgrid(*([w1] * d))), axis=0).ravel() / np.pi**(d/2)
            sysm = gs.System(d, 5, len(w), False, "minimal_pointcount_for_degree_n_PI")
            z = sysm.pack(x, w)
            self.assertLess(np.max(np.abs(sysm.evaluate(z))), 2e-14)

    def test_analytic_jacobian(self):
        rng = np.random.default_rng(42)
        for central, family in ((False, "minimal_pointcount_for_degree_n_PI"),
                                (True, "minimal_pointcount_for_degree_n_NI"),
                                (True, "equal_weights")):
            sysm = gs.System(3, 5, 9, central, family)
            x, w = gs.start(sysm, rng)
            z = sysm.pack(x, w)
            J = sysm.evaluate(z, True)
            v = rng.normal(size=len(z))
            h = 2e-6
            numeric = (sysm.evaluate(z + h*v) - sysm.evaluate(z - h*v))/(2*h)
            np.testing.assert_allclose(J@v, numeric, atol=1e-7, rtol=1e-7)

    def test_tiny_kernel_matches_compiled(self):
        rng = np.random.default_rng(42)
        for d in (2, 3, 4):
            for q in (1, 2):
                for central, family in ((False, "minimal_pointcount_for_degree_n_PI"),
                                        (True, "minimal_pointcount_for_degree_n_NI"),
                                        (True, "equal_weights")):
                    sysm = gs.System(d, q, 7, central, family)
                    x, w = gs.start(sysm, rng)
                    z = sysm.pack(x, w)
                    for jac in (False, True):
                        residual, matrix = gs.moments(x, w, sysm.e, q, sysm.free,
                                                      sysm.fixed, jac)
                        np.testing.assert_array_equal(sysm.evaluate(z, jac),
                                                      matrix if jac else residual)

    def test_equal_antipodal_expansion(self):
        rng = np.random.default_rng(1)
        sysm = gs.System(4, 3, 8, True, "equal_weights")
        x, w = gs.start(sysm, rng)
        x, w = sysm.expand(sysm.pack(x, w))
        np.testing.assert_array_equal(x[:4], -x[4:])
        np.testing.assert_array_equal(w, np.full(8, 1/8))
        self.assertEqual(len(sysm.e), 10)

    def test_signed_fit(self):
        sysm = gs.System(2, 1, 3, True, "minimal_pointcount_for_degree_n_NI")
        z, norm = sysm.fit(np.array([[0.7, 0.4], [0.0, 0.0]]),
                           np.array([1.2, -0.2]))
        x, w = sysm.expand(z)
        self.assertLessEqual(norm, 1e-14)
        self.assertIsNotNone(gs.validated("plane_gauss", 1, x, w, "NI",
                                         "minimal_pointcount_for_degree_n_NI"))

    def test_odd_origin(self):
        sysm = gs.System(2, 3, 5, True, "minimal_pointcount_for_degree_n_PI")
        x, w = gs.start(sysm, np.random.default_rng(2))
        x, w = sysm.expand(sysm.pack(x, w))
        np.testing.assert_array_equal(x[-1], [0, 0])
        self.assertAlmostEqual(w.sum(), 1)


if __name__ == "__main__":
    unittest.main()
