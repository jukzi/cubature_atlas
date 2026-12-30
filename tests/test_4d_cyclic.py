"""Check cyclic pentatope moment coverage and reject incomplete orbits."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d as v


class CyclicSimplexTests(unittest.TestCase):
    def test_every_homogeneous_moment_is_covered(self):
        # Degree ten includes the fixed exponent (2,2,2,2,2).
        for degree in (10, 12):
            full = v.PairSimplexBasis(degree, ())
            reduced = v.CyclicSimplexBasis(degree)
            covered = {}
            for exponent, exact in zip(reduced.exps, reduced.integrals):
                for shift in range(5):
                    covered[exponent[shift:] + exponent[:shift]] = exact
            self.assertEqual(covered, dict(zip(full.exps, full.integrals)))

    def test_bijection(self):
        bary = tuple(Fraction(i, 15) for i in range(1, 6))
        points = [(bary[i:] + bary[:i])[:4] for i in range(5)]
        weights = [Fraction(1, 120)] * 5
        match = v.paired_simplex_orbits(points, weights, (), cyclic=True)
        self.assertEqual(len(match), 1)
        self.assertEqual(len(match[0][0].points), 5)
        points[-1] = points[0]
        self.assertIsNone(v.paired_simplex_orbits(points, weights, (), cyclic=True))
