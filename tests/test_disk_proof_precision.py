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
