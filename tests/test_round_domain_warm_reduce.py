"""Analytic moment Jacobians and antipodal reconstruction on round domains."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"), str(ROOT/"tools")]
import round_domain_warm_reduce as warm


class WarmRoundTests(unittest.TestCase):
    def test_jacobian(self):
        for domain in ("shell", "torus"):
            for central in (False, True):
                with self.subTest(domain=domain, central=central):
                    basis = warm.Basis(domain, 3, central)
                    if domain == "shell":
                        p = np.array([.7, .85, .3, 1.2, .4, .8, .45, .55])
                    else:
                        p = np.array([.3, .8, .4, 1.2, .45, .55])
                    f, J = basis.residual(p, True)
                    d = np.random.default_rng(42).normal(size=len(p))
                    h = 1e-6
                    numerical = (basis.residual(p+h*d)-basis.residual(p-h*d))/(2*h)
                    np.testing.assert_allclose(J@d, numerical, rtol=2e-6, atol=1e-8)

    def test_pair_weight_and_geometry(self):
        for dom, radius in (("shell", .75), ("torus", 3.)):
            A = np.array([[radius, 0., 0., warm.VOLUME[dom]/2],
                          [-radius, 0., 0., warm.VOLUME[dom]/2]])
            B = warm.pairs(A)
            self.assertEqual(len(B), 1)
            basis = warm.Basis(dom, 1, True)
            X = warm.expand(dom, basis, warm.pack(dom, B))
            self.assertTrue(np.array_equal(X[0, :3], -X[1, :3]))
            self.assertEqual(X[0, 3], X[1, 3])
            self.assertTrue(warm.checked(dom, 1, X))

    def test_roundoff_polish_retains_surface_and_pairs(self):
        A = np.array([[3., 0., 0., warm.VOLUME["torus"]/2],
                      [-3., 0., 0., warm.VOLUME["torus"]/2]])
        B = warm.polish_torus(A, 1, True, 43, steps=3)
        self.assertEqual(len(B), len(A))
        self.assertTrue(np.array_equal(B[0, :3], -B[1, :3]))
        self.assertEqual(B[0, 3], B[1, 3])
        self.assertTrue(warm.checked("torus", 1, B))


if __name__ == "__main__":
    unittest.main()
