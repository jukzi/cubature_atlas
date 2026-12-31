"""Check exterior formulas against exact centroid moments."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d as v


class ExteriorTests(unittest.TestCase):
    def test_degree_one_exterior(self):
        # The simplex witness is outside only through the dependent coordinate.
        for domain, nodes, weights in [
            ("pentatope", [[F(3, 10)]*4, [F(1, 10)]*4], [F(1, 48)]*2),
            ("tesseract", [[F(2)]*4, [F(-1, 2)]*4], [F(16, 5), F(64, 5)]),
        ]:
            stored, proof = v.check(domain, 1, nodes, weights)
            self.assertTrue(stored["res_ok"])
            self.assertTrue(proof["proved"])
            self.assertEqual(proof["quality_proved"], "PO")

    def test_exterior_still_requires_positive_weights(self):
        for domain in ("pentatope", "tesseract"):
            nodes = [[F(2)]*4]
            self.assertIsNone(v.singleton_orbits(domain, nodes, [F(-1)], allow_exterior=True))
            self.assertIsNone(v.singleton_orbits(domain, nodes, [F(1)]))
