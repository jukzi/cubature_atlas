"""The existence proof must accept mixed-sign rules with a certified negative weight."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_disk as vd
import verify_rigorous as vr


class DiskSignedProof(unittest.TestCase):
    def test_one_negative_weight_is_sufficient(self):
        # The two positive weights sum to pi+1; the negative centre
        # subtracts 1. Reflection makes both degree-one moments zero.
        vd.bind(vr)
        X = [[F(0), F(0)], [F(1, 2), F(0)], [F(-1, 2), F(0)]]
        w = F("2.07079632679489661923132169163975144")
        stored, exist = vd.check(1, X, [F(-1), w, w])
        self.assertEqual(vr.verdict(dict(stored=stored, exist=exist, quality="NI")), (True, True))
        self.assertTrue(exist["neg"])
        self.assertFalse(exist["pos"])
        self.assertGreater(stored["margin_exact"], exist["dist"])


if __name__ == "__main__":
    unittest.main()
