"""Small deterministic tests; no nonlinear solve in unit suite."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from pyramid_eqw_orbit_layout_r31 import orbit_layouts
from pyramid_fixed_orbit_refit import System, expand, V

class LayoutTest(unittest.TestCase):
    def test_sizes(self):
        for degree in (3, 4, 5, 6):
            equations = System(degree).K - 1
            for count in range(5, 40):
                for c, a, d, g in orbit_layouts(count, degree, equations):
                    self.assertEqual(c + 4*(a+d) + 8*g, count)
                    self.assertGreaterEqual(c+2*(a+d)+3*g, equations)
                    self.assertTrue(a+d+g)
                    if degree >= 4:
                        self.assertTrue(d+g)
        self.assertIn((3, 0, 1, 0), orbit_layouts(7, 3, 5))
        self.assertIn((4, 2, 1, 0), orbit_layouts(16, 4, System(4).K-1))

    def test_moment_packing(self):
        rows = np.array([[0, 0, .3, V/7], [0, 0, .5, V/7],
                         [0, 0, .6, V/7], [.3, .3, .1, 4*V/7]])
        X, W = expand(rows)
        self.assertEqual(len(X), 7)
        np.testing.assert_allclose(W, V/7, rtol=0, atol=1e-16)
        system = System(3)
        F, *unused = system.evaluate(*rows[:, :3].T)
        expanded_F, *unused = system.evaluate(X[:,0]/(1-X[:,2]), X[:,1]/(1-X[:,2]), X[:,2])
        np.testing.assert_allclose(F @ rows[:,3], expanded_F @ W, rtol=1e-14, atol=1e-14)

if __name__ == "__main__":
    unittest.main()
