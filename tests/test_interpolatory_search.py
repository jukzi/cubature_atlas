"""The new family really integrates a complete unisolvent polynomial space."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT/"code")]
import add_interpolation as interp
import build_atlas as atlas
import interpolatory_search as search
from prepare_pr_rules import should_minimize


class InterpolatorySearchTests(unittest.TestCase):
    def test_second_degree_rules(self):
        for domain in search.DOMAINS:
            with self.subTest(domain=domain):
                cond,X,W = search.search(domain,2,seed=42,tries=3,seconds=8)
                self.assertEqual(len(W),interp.space_dimension(domain,2))
                self.assertGreater(min(W),0)
                self.assertLess(atlas.moment_residual(domain,2,X,W),atlas.RES_TOL)
                metrics = interp.interpolation_metrics(domain,X,interp.memory_budget())
                self.assertEqual(metrics["degree"],2)
                self.assertAlmostEqual(metrics["condition"],cond,places=8)
                self.assertFalse(should_minimize("own",domain,"PI","interpolation"))


if __name__=="__main__":
    unittest.main()
