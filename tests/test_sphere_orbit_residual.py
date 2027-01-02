"""The exact harmonic recurrence cache must not mix weighted orbit sums."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_rigorous
import verify_sphere


class SphereOrbitResidualTests(unittest.TestCase):
    def setUp(self):
        verify_sphere.bind(verify_rigorous)

    def test_equal_height_distinct_representatives(self):
        # Four points at one absolute height and squared radius, in
        # two different representative groups. E=0 gives exact integers.
        hm = verify_sphere.Harmonics(1, ([1, -1, 0, 0], [0, 0, 1, -1], [0, 0, 0, 0]), 0, [0, 0, 1, 1])
        hm.column(0)
        self.assertEqual(hm.exact[0][0][0], [2, 2])

        hm = verify_sphere.Harmonics(1, ([1, 0], [0, 1], [0, 0]), 0, [0, 1])
        hm.column(1)
        self.assertEqual(hm.exact[1][0][0], [1, 0])
        self.assertEqual(hm.exact[1][1][0], [0, 1])

    def test_unequal_weight_dual_tetrahedra(self):
        # Each regular tetrahedron is independently degree-two exact.
        # They share every absolute height but their weights differ.
        x = np.asarray([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / math.sqrt(3)
        w = np.asarray([math.pi / 3] * 4 + [2 * math.pi / 3] * 4)
        result = verify_sphere.prove_sphere(2, np.vstack((x, -x)), w)
        self.assertTrue(result["proved"], result)
        self.assertEqual(result["quality_proved"], "PI")
        self.assertLess(result["dist"], 1e-12)


    def test_published_tetrahedral_pairs(self):
        # Published 16-digit coordinates and weights are not altered.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
        from import_popov_2011 import expand
        from scipy.special import sph_harm_y

        for degree in (10, 13):
            x, w = map(np.asarray, expand(degree))
            theta = np.arccos(x[:,2] / np.linalg.norm(x,axis=1))
            phi = np.arctan2(x[:,1], x[:,0])
            expected = []
            for m in range(degree+1):
                for l in range(m,degree+1):
                    val = sph_harm_y(l,m,theta,phi) @ w
                    expected.append(val.real - (math.sqrt(4*math.pi) if l==0 else 0))
                    if m:
                        expected.append(val.imag)
            debug = {}
            with patch.object(verify_sphere,"MAX_REFINE",0):
                result = verify_sphere.prove_sphere(degree,x,w,debug=debug)
            self.assertTrue(result["proved"], result)
            self.assertEqual(result["quality_proved"], "PI")
            self.assertLess(result["dist"], 1e-12)
            np.testing.assert_array_less(np.abs(np.asarray(expected)-(debug["Flo"]+debug["Fhi"])/2),np.full(len(expected),2e-14))
            # Independent per-orbit weight columns of the Jacobian:
            # no differentiation or recurrence is needed for these columns.
            # The different weights remain attached to their own points.
            for j, rep in enumerate(debug["reps"]):
                pts = np.asarray(rep["keys"])
                pts /= np.linalg.norm(pts,axis=1)[:,None]
                t = np.arccos(pts[:,2])
                p = np.arctan2(pts[:,1],pts[:,0])
                col = []
                for m in range(degree+1):
                    for l in range(m,degree+1):
                        val = np.sum(sph_harm_y(l,m,t,p))
                        col.append(val.real)
                        if m:
                            col.append(val.imag)
                np.testing.assert_allclose(debug["Jm"][:,j],col,rtol=0,atol=2e-12)

if __name__ == "__main__":
    unittest.main()
