"""Regression tests for positive Hermite interpolation searches."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import gaussian_interpolation_search as search
import add_interpolation as interp
import build_atlas as atlas


class GaussianInterpolationSearchTest(unittest.TestCase):
    def test_exact_cardinality_and_stock_moments(self):
        for domain in search.DOMAINS:
            with self.subTest(domain=domain):
                degree = 2
                n = interp.space_dimension(domain,degree)
                result = search.search(domain,degree,n,seed=42,tries=3,seconds=12)
                self.assertIsNotNone(result)
                cond,X,W = result
                self.assertEqual(len(X),n)
                self.assertTrue(np.all(W>0))
                self.assertLessEqual(atlas.moment_residual(domain,degree,X,W),atlas.RES_TOL)
                metrics = interp.interpolation_metrics(domain,X,interp.memory_budget())
                self.assertEqual(metrics["degree"],degree)
                self.assertAlmostEqual(metrics["condition"],cond)

    def test_smaller_cardinality_rejected(self):
        for domain in search.DOMAINS:
            with self.subTest(domain=domain):
                n = interp.space_dimension(domain,3)
                with self.assertRaisesRegex(ValueError,"requires exactly"):
                    search.search(domain,3,n-1)


if __name__ == "__main__":
    unittest.main()
