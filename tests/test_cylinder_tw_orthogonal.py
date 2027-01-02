"""Stable cylinder moment basis checks for the accelerated TW search."""

import unittest
import numpy as np
from cylinder_tw_orthogonal import eval_basis, mapped, inverse
from round_volume_warm import modes, shape


class CylinderTWOrthogonalTests(unittest.TestCase):
    def test_numba_basis_matches_reference(self):
        points = np.random.default_rng(42).uniform(-0.6, 0.6, (25, 3))
        for symmetry in ("none", "central"):
            mode = modes(17, symmetry)
            values, gradients = eval_basis(points, mode, 17)
            expected, derivatives = shape(
                "cylinder", mode, points[:, :2], points[:, 2], True
            )
            np.testing.assert_allclose(values, expected, rtol=0, atol=2e-12)
            np.testing.assert_allclose(gradients, derivatives, rtol=0, atol=2e-11)

    def test_map_roundtrip(self):
        points = np.random.default_rng(52).uniform(-0.6, 0.6, (20, 3))
        actual, s, h = mapped(inverse(points))
        np.testing.assert_allclose(actual, points, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            s * s, 1 - (points[:, :2] ** 2).sum(1), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(h, 1 - points[:, 2] ** 2, rtol=0, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
