"""The disk proof must retain high-precision stored centres when necessary."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_disk as vd


class DiskProofPrecision(unittest.TestCase):
    def test_exact_polynomial_grid(self):
        for bits in (60, 110):
            x = Fraction(3, 8)
            y = Fraction(1, 4)
            exact = vd.Exact([(2, 0, 0), (2, 2, 0), (2, 2, 1)],
                             [int(x * (1 << bits))],
                             [int(y * (1 << bits))], coord_bits=bits)
            den = 1 << (2 * bits)
            grad_den = 1 << bits
            self.assertEqual([Fraction(row[0], den) for row in exact.val],
                             [2 * (x*x+y*y)-1, x*x-y*y, 2*x*y])
            self.assertEqual([Fraction(row[0], grad_den) for row in exact.gx],
                             [4*x, 2*x, 2*y])
            self.assertEqual([Fraction(row[0], grad_den) for row in exact.gy],
                             [4*y, -2*y, 2*x])

    def test_exact_axis_group_deviation(self):
        # A D2 orbit is represented exactly by signs, not sin(pi).
        # Check all four weights, including variations on nonrepresentatives.
        F = Fraction
        X = [[F(3, 8), F(1, 4)], [F(3, 8), F(-1, 4)],
             [F(-3, 8), F(1, 4)], [F(-3, 8), F(-1, 4)],
             [0, F(1, 2)], [0, F(-1, 2)], [0, 0]]
        W = [F(1, 8)] * 7
        W[2] += F(1, 1 << 80)
        group = [np.diag(s) for s in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
        k, refl, orbits = vd.find_orbits(np.array(X, float), np.array(W, float), group)
        gx = [(3 << 57, 1 << 58), (1 << 59, 0), (0, 0)]
        wt = [1 << 87] * 3
        devx, devw = vd.axis_group_deviation(X, W, orbits, gx, wt, k, refl, 60, 90)
        self.assertLessEqual(devx, F(1, 10**39))
        self.assertEqual(devw, F(1, 1 << 80))
        X[2][0] += F(1, 10**18)
        devx, _ = vd.axis_group_deviation(X, W, orbits, gx, wt, k, refl, 60, 90)
        self.assertGreaterEqual(devx, F(1, 10**18))
        self.assertLess(devx, F(2, 10**18))
        orbits[0]["nodes"] = [0, 1, 2, 4]
        self.assertIsNone(vd.axis_group_deviation(X, W, orbits, gx, wt, k, refl, 60, 90))

    def test_retry_only_for_precise_failed_centres(self):
        group = [np.eye(2)]
        weights = [Fraction(1)]
        fail = ({"res_ok": True}, {"proved": False, "reason": "Krawczyk test failed"})
        success = ({"res_ok": True}, {"proved": True})
        with patch("atlas_symmetry.disk_maps", return_value=group):
            with patch.object(vd, "prove_group", side_effect=[fail, success]) as prove:
                result = vd.prove_disk(3, [[Fraction("0.123456789012345678901234567890123"), 0]], weights)
                self.assertEqual(result, success)
                self.assertEqual(prove.call_args.kwargs, {"coord_bits": 110, "weight_bits": 140})
            with patch.object(vd, "prove_group", return_value=fail) as prove:
                self.assertEqual(vd.prove_disk(3, [[Fraction("0.1234567890123456"), 0]], weights), fail)
                self.assertEqual(prove.call_count, 1)
