"""Regression tests for the blocked spherical harmonic Gram recurrence."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import eval_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from spherical_harmonic_gram import harmonic_gram


def full_recurrence(dots, degree):
    prev = np.ones_like(dots)
    gram = prev.copy()
    if degree:
        current = dots.copy()
        gram += 3 * current
        for ell in range(2, degree + 1):
            following = ((2 * ell - 1) * dots * current - (ell - 1) * prev) / ell
            gram += (2 * ell + 1) * following
            prev, current = current, following
    return gram


class SphericalHarmonicGramTests(unittest.TestCase):
    def test_exact_recurrence_with_partial_row_block(self):
        rng = np.random.default_rng(42)
        dots = rng.uniform(-1, 1, (37, 37))
        dots[0, :2] = [-1, 1]
        for degree in (0, 1, 7, 51, 81):
            expected = full_recurrence(dots, degree)
            for block_rows in (1, 7, 32, 99):
                np.testing.assert_array_equal(
                    harmonic_gram(dots, degree, block_rows=block_rows), expected
                )

    def test_agrees_with_direct_legendre_evaluation(self):
        rng = np.random.default_rng(42)
        dots = rng.uniform(-1, 1, (27, 27))
        dots[0, :2] = [-1, 1]
        for degree in (0, 1, 8, 51):
            expected = np.zeros_like(dots)
            for ell in range(degree + 1):
                expected += (2 * ell + 1) * eval_legendre(ell, dots)
            np.testing.assert_allclose(harmonic_gram(dots, degree), expected,
                                       rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
