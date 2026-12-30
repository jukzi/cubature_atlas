"""Exact positive weighted signed-permutation proof tests."""
from fractions import Fraction as F
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sphere3_signed_permutation_proof import (
    homogeneous_exponents, prove_signed_permutations, signed_patterns,
)


class FixedOrbitTests(unittest.TestCase):
    def setUp(self):
        # The 24-cell: axes and hypercube vertices with equal weights.
        self.points = sorted(signed_patterns((F(0), F(0), F(0), F(1))) |
                             signed_patterns((F(1, 2),) * 4))
        self.weights = [F(1, 24)] * len(self.points)

    def test_exact_24_cell(self):
        result = prove_signed_permutations(5, self.points, self.weights)
        self.assertTrue(result["proved"])
        self.assertEqual(result["equations"], 2)
        self.assertEqual(result["dist_exact"], 0)

    def test_approximate_coordinates_and_weights(self):
        # Keep the complete orbit but round its absolute coordinate.
        x = [tuple(v * (1 + F(1, 10**15)) if abs(v) == F(1, 2) else v for v in p)
             for p in self.points]
        w = [v + F(1, 10**15) for v in self.weights]
        result = prove_signed_permutations(5, x, w)
        self.assertTrue(result["proved"])
        self.assertGreaterEqual(result["dist_exact"], F(1, 10**15))
        self.assertLess(result["dist_exact"], F(1, 10**12))

    def test_missing_duplicate_orbit_member(self):
        self.assertIsNone(prove_signed_permutations(5, self.points[:-1], self.weights[:-1]))
        self.assertIsNone(prove_signed_permutations(5, self.points[:-1] + [self.points[0]], self.weights))

    def test_wrong_weights_or_degree_rejected(self):
        self.assertIsNone(prove_signed_permutations(5, self.points, [F(1, 25)] * 24))
        self.assertIsNone(prove_signed_permutations(7, self.points, self.weights))

    def test_partition_count(self):
        self.assertEqual(len(list(homogeneous_exponents(15))), 54)


if __name__ == "__main__":
    unittest.main()
