"""Roundoff-only D2 repair preserves the numerical boundary ring."""
import unittest
from fractions import Fraction
import numpy as np
from snap_disk_d2 import snap


class SnapDiskD2Tests(unittest.TestCase):
    def test_exact_reflected_orbits(self):
        angles = np.arange(6) * np.pi / 3
        ring = np.c_[np.cos(angles), np.sin(angles)]
        ring[np.abs(ring) < 1e-15] = 0.0
        nodes = np.r_[ring, [[.3, 0.], [-.3, 0.], [0., 0.]]]
        weights = [.2] * 6 + [.3, .3, .5]
        rule = dict(domain="disk", family="boundary_collocated",
                    origin="found", quality="PI", nodes=nodes.tolist(),
                    weights=weights)
        dx, dw = snap(rule)
        self.assertLess(dx, 5e-14)
        self.assertLess(dw, 5e-14)
        exact = {(Fraction(x), Fraction(y), Fraction(w))
                 for (x, y), w in zip(rule["nodes"], rule["weights"])}
        for x, y, w in exact:
            self.assertIn((-x, y, w), exact)
            self.assertIn((x, -y, w), exact)
        np.testing.assert_allclose(np.linalg.norm(np.asarray(rule["nodes"][:6], float),
                                                 axis=1), 1.0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
