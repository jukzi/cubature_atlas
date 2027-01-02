"""Regression checks for the fully symmetric Gaussian solver."""
import sys
import unittest
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import gaussian_symmetric_search as gs
from rule_io import load_rule, write_rule


class GaussianSymmetricSearchTests(unittest.TestCase):
    def test_orbit_sizes_and_symmetry(self):
        for d in (2, 3, 4):
            for shape in gs.orbit_types(d):
                u = np.r_[np.linspace(.2, .5, len(shape)), 1.]
                x, w = gs.expand([shape], d, u)
                self.assertEqual(len(x), gs.orbit_size(d, shape))
                self.assertEqual(len(np.unique(x, axis=0)), len(x))
                self.assertAlmostEqual(w.sum(), np.pi**(d/2))
                self.assertTrue(gs.atlas_symmetry.best_symmetric_rule(
                    dict(domain=list(gs.DOMAINS)[d-2], nodes=x, weights=w)))

    def test_analytic_jacobian(self):
        for d in (2, 3, 4):
            layout = [(), (1,), (1,)*(d-1), (d,)]
            eq = gs.equations(d, 9)
            x = gs.random_start(layout, d, 9, np.random.default_rng(42))
            coords, starts = gs.parameters(layout, d)
            _, J = gs.invariant_system(x, coords, starts, eq, 9)
            for i in range(len(x)):
                h = 2e-6
                y = x.copy()
                z = x.copy()
                y[i] += h
                z[i] -= h
                a = gs.invariant_system(y, coords, starts, eq, 9)[0]
                b = gs.invariant_system(z, coords, starts, eq, 9)[0]
                np.testing.assert_allclose(J[:, i], (a-b)/(2*h), rtol=2e-7, atol=2e-7)

    def test_degree_three_axes_with_unbounded_coordinates(self):
        for dom, d in gs.DOMAINS.items():
            layout = [(1,)]
            u = np.array([np.sqrt(d/2), 1.])
            x, w = gs.valid(dom, 3, layout, u)
            self.assertEqual(len(w), 2*d)
            self.assertGreaterEqual(abs(x).max(), 1.)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"rule.json"
                write_rule(path, dict(domain=dom, degree=3, nodes=x.tolist(),
                                      weights=w.tolist(), family=gs.FAMILY, quality="PI"))
                recovered, z, _ = gs.starts_from_rule(path, d)
                self.assertEqual(recovered, layout)
                np.testing.assert_allclose(u, z, atol=2e-11)

    def test_bounded_partition_enumeration(self):
        self.assertEqual(gs.equations(2, 7).shape, (6, 2, 2))
        self.assertEqual(gs.equations(3, 7).shape, (7, 6, 3))
        self.assertEqual(gs.equations(4, 9).shape, (12, 24, 4))


if __name__ == "__main__":
    unittest.main()
