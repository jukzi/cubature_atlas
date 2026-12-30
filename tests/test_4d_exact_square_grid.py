"""Exact fixed-grid moment proofs for singular fully symmetric 4D rules."""
from fractions import Fraction as F
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from verify_4d import check, exact_square_grid


def lobatto_seven():
    # The compact 225-node degree-7 SBP rule has only three squared
    # abscissae: 0, 3/7, 1. Its nearly zero but positive orbit weight
    # makes the unrestricted Newton problem particularly ill-conditioned.
    a = F("0.6546536707079772")
    records = [
        ((0, 0, 0, 0), "1.309811525166194"),
        ((0, 0, 0, 1), "0.1828196289965191"),
        ((0, 0, a, 1), "0.031028338714782878"),
        ((0, 0, 1, 1), "7.153376633420053e-18"),
        ((0, a, a, a), "0.29781325166191835"),
        ((0, 1, 1, 1), "0.019371680911680976"),
        ((a, a, a, 1), "0.024817770971826532"),
        ((1, 1, 1, 1), "9.999999999500917e-7"),
    ]
    X, W = [], []
    for key, w in records:
        points = {p for perm in set(itertools.permutations(map(F, key)))
                  for p in itertools.product(*[(-v, v) if v else (v,) for v in perm])}
        X.extend(sorted(points))
        W.extend([F(w)] * len(points))
    return X, W


class ExactSquareGridTests(unittest.TestCase):
    def test_singular_lobatto_moments_and_positive_weights(self):
        X, W = lobatto_seven()
        self.assertEqual(len(X), 225)
        result = exact_square_grid(7, X, W)
        self.assertTrue(result["proved"])
        self.assertTrue(result["pos"])
        self.assertEqual((result["equations"], result["rank"], result["orbits"]), (7, 6, 8))
        self.assertLess(result["dist_exact"], F(1, 10**13))
        # Through the normal verifier, including the independent exact
        # residual of the original decimal nodes and stored weights.
        with patch("verify_4d.precise_inverse",side_effect=AssertionError("exact grid must not require Newton inverse")):
            stored, exist = check("tesseract", 7, X, W)
        self.assertTrue(stored["res_ok"])
        self.assertLess(stored["res_bound"], 1e-15)
        self.assertEqual(stored["margin_exact"], 0)
        self.assertTrue(exist["proved"])
        self.assertEqual(exist["quality_proved"], "PI")

    def test_rejects_missing_orbits_wrong_degree_and_distant_weights(self):
        X, W = lobatto_seven()
        self.assertIsNone(exact_square_grid(7, X[:-1], W[:-1]))
        self.assertIsNone(exact_square_grid(7, X[:-1] + [X[0]], W))
        self.assertIsNone(exact_square_grid(9, X, W))
        self.assertIsNone(exact_square_grid(7, X, [w + F(1, 1000) for w in W]))
        self.assertIsNone(exact_square_grid(7, X, [F(0)] + W[1:]))
        self.assertIsNone(exact_square_grid(7, X, [-W[0]] + W[1:]))

    def test_does_not_snap_interior_points_onto_the_boundary(self):
        X, W = lobatto_seven()
        moved = [tuple(v * (1 - F(1, 10**15)) if abs(v) == 1 else v for v in p) for p in X]
        self.assertIsNone(exact_square_grid(7, moved, W))


if __name__ == "__main__":
    unittest.main()
