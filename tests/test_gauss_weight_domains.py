"""The domains with the weight exp(-r^2): moments, symmetry aliases and the interval proof."""
import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import atlas_symmetry
import build_atlas
import gauss_weight_proof

DOMAINS = {"line_gauss": 1, "plane_gauss": 2, "space_gauss": 3, "hyperspace_gauss": 4}


def hermite_product(d, m):
    x, w = np.polynomial.hermite.hermgauss(m)
    X = np.array(list(itertools.product(x, repeat=d)))
    W = np.array([np.prod(c) for c in itertools.product(w, repeat=d)])
    return X, W


class GaussWeightDomainTests(unittest.TestCase):
    def test_moments_of_product_rules(self):
        for dom, d in DOMAINS.items():
            X, W = hermite_product(d, 3)
            self.assertAlmostEqual(W.sum(), math.pi ** (d / 2), places=12)
            for a in itertools.product(range(6), repeat=d):
                if sum(a) > 5:
                    continue
                exact = 0.0 if any(v % 2 for v in a) else math.exp(sum(math.lgamma((v + 1) / 2) for v in a))
                self.assertAlmostEqual((W * np.prod(X ** np.array(a), axis=1)).sum(), exact, places=11, msg=(dom, a))

    def test_symmetry_aliases(self):
        for dom, like in (("line_gauss", "interval"), ("space_gauss", "ball"), ("hyperspace_gauss", "hyperball")):
            X, W = hermite_product(DOMAINS[dom], 2)
            rule = {"domain": dom, "nodes": [list(map(float, x)) for x in X], "weights": [float(w) for w in W]}
            self.assertEqual(atlas_symmetry.rule_symmetry_key(rule), "full", dom)
            self.assertEqual(atlas_symmetry.LIKE[dom], like)

    def test_interval_proof_of_product_rules(self):
        for dom, d in DOMAINS.items():
            m = 2 if d == 4 else 3
            X, W = hermite_product(d, m)
            stored, exist = gauss_weight_proof.check(dom, len(W), X, W)
            self.assertTrue(exist, (dom, stored, exist))

    def test_unbounded_domain_has_no_margin(self):
        self.assertEqual(build_atlas.margin("plane_gauss", np.array([[5.0, -7.0]])), 1.0)


if __name__ == "__main__":
    unittest.main()
