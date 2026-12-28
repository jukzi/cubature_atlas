"""Tests of the stored Gauss-Lobatto and Clenshaw-Curtis rules: complete up to degree 200 and exact."""

import glob
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from build_atlas import moment_residual


def load(family):
    rules = {}
    from rule_paths import domain_directory
    for path in glob.glob(os.path.join(domain_directory(os.path.join(ROOT, "rules"), family, "interval"), "*.json")):
        with open(path, encoding="utf8") as fh:
            rule = json.load(fh)
        rules[rule["degree"]] = rule
    return rules


class LobattoClenshawCurtisTests(unittest.TestCase):
    def test_every_interval_formula_family_covers_every_degree_up_to_200(self):
        for family in ("gauss_legendre", "gauss_lobatto", "clenshaw_curtis", "newton_cotes"):
            with self.subTest(family=family):
                degrees = sorted(load(family))
                # complete up to degree 201; single higher degrees (e.g. 251, 501) are allowed
                self.assertEqual([d for d in degrees if d <= 201], list(range(1, 202, 2)))

    def test_nodes_and_exactness(self):
        for family in ("gauss_lobatto", "clenshaw_curtis"):
            for degree, rule in load(family).items():
                with self.subTest(rule=rule["id"]):
                    x, w = np.array(rule["nodes"]).T
                    n = len(x)
                    self.assertEqual(degree, 2 * n - 3 if family == "gauss_lobatto" else (1 if n == 2 else n))
                    self.assertEqual((x[0], x[-1]), (-1, 1))
                    self.assertGreater(w.min(), 0)
                    self.assertLess(moment_residual("interval", degree, x[:, None], w), 1e-13)
                    if family == "clenshaw_curtis":
                        np.testing.assert_allclose(x, -np.cos(np.pi * np.arange(n) / (n - 1)), rtol=0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
