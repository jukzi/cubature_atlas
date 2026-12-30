"""Regression tests for the shell's orbit-reduced interval proof."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from orbit_domain_proof import check, VOLUME


class ShellSignedOrbitTests(unittest.TestCase):
    def assert_proof(self, points, weights, quality):
        Xq = [[Fraction(float(c)) for c in p] for p in points]
        Wq = [Fraction(float(w)) for w in weights]
        stored, proof = check("shell", 1, Xq, Wq)
        self.assertTrue(stored["res_ok"], stored)
        self.assertEqual(stored["quality_exact"], quality)
        self.assertTrue(proof["proved"], proof)
        self.assertEqual(proof["quality_proved"], quality)
        self.assertLess(proof["dist"], 1e-10)
        self.assertEqual(proof["pos"], quality[0] == "P")
        self.assertEqual(proof["neg"], quality[0] == "N")
        self.assertEqual(proof["inside"], quality[1] == "I")
        self.assertEqual(proof["outside"], quality[1] == "O")

    def test_centroid_in_hole(self):
        self.assert_proof([(0, 0, 0)], [VOLUME["shell"]], "PO")

    def test_positive_shell(self):
        self.assert_proof([(-0.75, 0, 0), (0.75, 0, 0)], [VOLUME["shell"] / 2] * 2, "PI")

    def test_signed_exterior_shell(self):
        self.assert_proof([(-1.25, 0, 0), (0, 0, 0), (1.25, 0, 0)],
                          [-1, VOLUME["shell"] + 2, -1], "NO")

    def test_signed_interior_shell(self):
        self.assert_proof([(-0.9, 0, 0), (-0.75, 0, 0), (0.75, 0, 0), (0.9, 0, 0)],
                          [-1, VOLUME["shell"] / 2 + 1, VOLUME["shell"] / 2 + 1, -1], "NI")

    def test_wrong_moment_rejected(self):
        stored, proof = check("shell", 1, [[Fraction(0)] * 3], [Fraction(1)])
        self.assertFalse(stored["res_ok"])
        self.assertFalse(proof["proved"])


if __name__ == "__main__":
    unittest.main()
