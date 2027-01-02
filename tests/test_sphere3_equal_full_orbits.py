"""Small degree-nine B4 invariant moment regression."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'tools'))
from sphere3_equal_full_orbits import TARGET, generator, invariants, expand, SIZES
from build_atlas import moment_residual


class Sphere3EqualFullOrbitsTests(unittest.TestCase):
    def test_invariant_target_and_224_node_layout(self):
        np.testing.assert_allclose(TARGET, [1/4, 1/48, 1/1920, 11/160], atol=1e-15)
        kinds = [4, 4, 6, 6]

        def residual(params):
            return sum(SIZES[k] * invariants(generator(k, t))
                       for k, t in zip(kinds, params)) / 224 - TARGET

        fit = least_squares(residual, [.28788, .15028, .12929, .32864], gtol=1e-14)
        x = np.vstack([expand(generator(k, t)) for k, t in zip(kinds, fit.x)])
        self.assertEqual(len(x), 224)
        self.assertEqual(len(np.unique(np.round(x, 9), axis=0)), 224)
        self.assertLess(moment_residual('sphere3', 9, x, np.full(224, 2*np.pi**2/224)), 1e-12)


if __name__ == '__main__':
    unittest.main()
