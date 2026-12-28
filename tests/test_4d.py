"""4D domains tesseract ([-1,1]^4) and pentatope (simplex x_i >= 0, sum <= 1): geometry, symmetry and integration."""

from itertools import product
from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import atlas_symmetry
import build_atlas


def gauss_tensor(m):
    x, w = np.polynomial.legendre.leggauss(m)
    X = np.array(list(product(x, repeat=4)))
    W = np.array([np.prod(c) for c in product(w, repeat=4)])
    return X, W


class FourDimensionalTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(build_atlas.DIM["tesseract"], 4)
        self.assertEqual(build_atlas.DIM["pentatope"], 4)
        self.assertEqual(build_atlas.VOL["tesseract"], 16.0)
        self.assertAlmostEqual(build_atlas.VOL["pentatope"], 1 / 24)
        self.assertTrue(build_atlas.ID_RE.match("CA-C4-17-1384-PI-FR"))
        self.assertTrue(build_atlas.ID_RE.match("CA-T4-16-1055-PI-FR"))

    def test_margin(self):
        self.assertAlmostEqual(build_atlas.margin("tesseract", np.array([[0.0, 0.5, -0.5, 1.0]])), 0.0)
        self.assertLess(build_atlas.margin("tesseract", np.array([[0.0, 0.5, -0.5, 1.1]])), 0)
        self.assertAlmostEqual(build_atlas.margin("pentatope", np.array([[0.2, 0.2, 0.2, 0.2]])), 0.2)
        self.assertLess(build_atlas.margin("pentatope", np.array([[0.3, 0.3, 0.3, 0.3]])), 0)

    def test_exact_moments_of_the_tensor_rule(self):
        X, W = gauss_tensor(3)
        self.assertLess(build_atlas.moment_residual("tesseract", 5, X, W), 1e-14)
        self.assertGreater(build_atlas.moment_residual("tesseract", 6, X, W), 1e-6)
        self.assertAlmostEqual(W.sum(), 16.0)

    def test_pentatope_moments(self):
        # the centroid rule is exact for degree 1, the volume is 1/24
        X = np.full((1, 4), 0.2)
        W = np.array([1 / 24])
        self.assertLess(build_atlas.moment_residual("pentatope", 1, X, W), 1e-15)
        self.assertGreater(build_atlas.moment_residual("pentatope", 2, X, W), 1e-4)

    def test_group_orders(self):
        self.assertEqual(len(atlas_symmetry.domain_maps("tesseract")), 384)
        self.assertEqual(len(atlas_symmetry.domain_maps("pentatope")), 120)
        r = dict(domain="tesseract", nodes=[[a, b, c, d] for a, b, c, d in product((-0.5, 0.5), repeat=4)], weights=[1.0] * 16)
        self.assertEqual(atlas_symmetry.rule_symmetry_key(r), "full")
        r = dict(domain="tesseract", nodes=[[0.1, 0.2, 0.3, 0.4], [-0.1, -0.2, -0.3, -0.4]], weights=[1.0, 1.0])
        self.assertEqual(atlas_symmetry.rule_symmetry_key(r), "g2")
        r = dict(domain="pentatope", nodes=[[0.2, 0.2, 0.2, 0.2]], weights=[1 / 24])
        self.assertEqual(atlas_symmetry.rule_symmetry_key(r), "full")

    def test_literature_rules(self):
        import json
        root = Path(__file__).resolve().parents[1] / "rules" / "literature" / "4d" / "frontin_2021"
        files = sorted(root.glob("*/CA-*.json"))
        if not files:
            self.skipTest("no 4D rule files")
        from rule_io import unpack_rule
        for path in files:
            r = unpack_rule(json.loads(path.read_text(encoding="utf8")))
            dom = r["domain"]
            X = np.array(r["nodes"], dtype=float)
            W = np.array(r["weights"], dtype=float)
            self.assertLess(build_atlas.moment_residual(dom, r["degree"], X, W), 1e-11, path.name)
            self.assertGreaterEqual(build_atlas.margin(dom, X), 0.0, path.name)
            self.assertGreater(W.min(), 0.0, path.name)
            self.assertEqual(r["symmetry"], "full", path.name)


if __name__ == "__main__":
    unittest.main()
