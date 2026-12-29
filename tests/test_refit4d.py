"""Analytic Jacobian checks for positive interior 4D point elimination."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import refit4d


class Refit4DTests(unittest.TestCase):
    def test_interior_jacobian(self):
        for domain, cls in [('pentatope', refit4d.SimplexBasis),
                            ('tesseract', refit4d.CubeBasis)]:
            with self.subTest(domain=domain):
                basis = cls(4, 4)
                rng = np.random.default_rng(42)
                q = rng.normal(0, .3, (6, 5))
                q[:, 0] = np.log(1/6) + q[:, 0]
                q = q.ravel()
                x, w = refit4d.decompose(domain, q)
                self.assertGreater(w.min(), 0)
                self.assertGreater(refit4d.margin(domain, x), 0)
                _, jac = refit4d.evaluate_parameters(basis, domain, q)
                fd = approx_derivative(
                    lambda v: refit4d.evaluate_parameters(basis, domain, v)[0],
                    q, method='3-point')
                np.testing.assert_allclose(jac, fd, rtol=2e-6, atol=2e-8)


if __name__ == '__main__':
    unittest.main()
