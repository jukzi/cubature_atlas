"""Small algebra tests for the radial full-symmetry TW system."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from spherical_density_orbits import core, setup, materialize, SIZES, NV
from atlas_symmetry import sorted_rows


class SphericalDensityOrbitsTests(unittest.TestCase):
    def test_derivatives_and_expanded_moments(self):
        for domain in ("ball", "shell"):
            with self.subTest(domain=domain):
                ks = np.array([1, 2, 3, 4, 5, 6] if domain == "shell" else [0, 1, 2, 3, 4, 5, 6])
                p = np.array([.64, .72, .81, .67, .21, .87, .23, .95, .19, .41])
                E, y, A = setup(domain, 7)
                value, jac = core(p, ks, E, domain == "shell")
                delta = 1.e-6
                for i in range(len(p)):
                    pert = np.zeros(len(p))
                    pert[i] = delta
                    plus = core(p + pert, ks, E, domain == "shell")[0]
                    minus = core(p - pert, ks, E, domain == "shell")[0]
                    np.testing.assert_allclose(jac[:,i], (plus-minus)/(2*delta), atol=1e-8, rtol=1e-7)
                x, w = materialize(ks, p, domain)
                self.assertEqual(len(x), sum(SIZES[ks]))
                self.assertEqual(len(p), sum(NV[ks]))
                actual = np.prod(x[:,None,:]**(2*E), axis=2).T @ w / w.sum()
                np.testing.assert_allclose(value, actual, atol=1e-14)
                rows = sorted_rows(np.column_stack([x,w]))
                reflected = sorted_rows(np.column_stack([-x[:,[1,2,0]],w]))
                np.testing.assert_allclose(rows, reflected, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
