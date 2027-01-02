"""Concentric regular polygons: check actual Gaussian moments and symmetry."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
from gaussian_equal_regular_rings import construct, radial_layout
from gaussian_search import atlas, validated
from atlas_symmetry import best_symmetric_rule, rule_symmetry_key


class GaussianEqualRegularRingsTest(unittest.TestCase):
    def test_exactness_and_orbits(self):
        for degree, n, key in ((5,13,'d6'),(6,56,'d8'),(7,56,'d8')):
            with self.subTest(degree=degree):
                x = construct(degree)
                w = np.full(n,1/n)
                self.assertEqual(len(x),n)
                self.assertLess(validated("plane_gauss",degree,x,w,"PI","equal_weights"),1e-12)
                r = dict(domain="plane_gauss",nodes=x.tolist(),weights=(w*math.pi).tolist())
                self.assertEqual(rule_symmetry_key(r),key)
                self.assertTrue(best_symmetric_rule(r))
                self.assertGreater(pdist(x).min(),.16)

    def test_radial_moments(self):
        for degree in (5,6,7):
            t, counts, _, origin = radial_layout(degree)
            mass = np.asarray(counts)/(sum(counts)+origin)
            for k in range(1,degree//2+1):
                self.assertAlmostEqual(mass @ t**k, math.factorial(k), places=13)
            self.assertTrue(np.all(t>0))

    def test_degree_six_and_seven_share_exact_polygon_layout(self):
        # The exact-degree viewer has separate controls for 6 and 7.
        np.testing.assert_array_equal(construct(6),construct(7))


if __name__ == "__main__":
    unittest.main()
