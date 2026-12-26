"""The domain sphere: the unit sphere S^2 in R^3 with surface measure (area 4 pi)."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import atlas_symmetry
import build_atlas
import render_pr_rules


def octahedron():
    X = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    return X, np.full(6, 4 * math.pi / 6)


class SphereTests(unittest.TestCase):
    def test_moments(self):
        exps, vals = build_atlas.monomials("sphere", 4)
        got = dict(zip(map(tuple, exps.tolist()), vals))
        self.assertAlmostEqual(got[(0, 0, 0)], 4 * math.pi)
        self.assertAlmostEqual(got[(2, 0, 0)], 4 * math.pi / 3)
        self.assertAlmostEqual(got[(4, 0, 0)], 4 * math.pi / 5)
        self.assertAlmostEqual(got[(2, 2, 0)], 4 * math.pi / 15)
        self.assertEqual(got[(1, 0, 0)], 0.0)

    def test_octahedron_degree_three(self):
        X, W = octahedron()
        self.assertLess(build_atlas.moment_residual("sphere", 3, X, W), 1e-14)
        self.assertGreater(build_atlas.moment_residual("sphere", 4, X, W), 0.1)

    def test_margin_is_distance_from_the_sphere(self):
        X, _ = octahedron()
        self.assertEqual(build_atlas.margin("sphere", X), 0.0)
        self.assertAlmostEqual(build_atlas.margin("sphere", X * 1.01), -0.01)
        self.assertEqual(build_atlas.quality(1.0, 0.0), "PI")
        self.assertEqual(build_atlas.quality(1.0, -0.01), "PO")

    def test_symmetry_is_the_octahedral_group(self):
        X, W = octahedron()
        self.assertEqual(len(atlas_symmetry.domain_maps("sphere")), 48)
        r = dict(domain="sphere", nodes=X, weights=W)
        self.assertEqual(atlas_symmetry.rule_symmetry_key(r), "full")

    def test_rule_id_and_quality(self):
        X, W = octahedron()
        rule = dict(id="CA-S2-03-6-PI-LEB", family="lebedev_laikov_1999", domain="sphere", degree=3, dimension=3,
                    points=6, symmetry="full", quality="PI", nodes=X.tolist(), weights=W.tolist(), _path=__file__)
        errors = build_atlas._check_rule_data(rule["family"], "LEB", "PI", "sphere", rule, rule["id"] + ".json",
                                              require_proof=False)
        self.assertEqual(errors, [])
        rule["nodes"] = (X * 1.001).tolist()
        errors = build_atlas._check_rule_data(rule["family"], "LEB", "PI", "sphere", rule, rule["id"] + ".json",
                                              require_proof=False)
        self.assertTrue(errors)

    def test_angle_coordinates(self):
        self.assertEqual(render_pr_rules.angle_point("sphere", [0.0, 0.0, 1.0])[1], 1.0)
        self.assertAlmostEqual(render_pr_rules.angle_point("sphere", [0.0, 1.0, 0.0])[0], 0.5)
        self.assertTrue(render_pr_rules.in_domain("sphere", [0.0, 0.6, 0.8]))
        self.assertFalse(render_pr_rules.in_domain("sphere", [0.0, 0.6, 0.9]))


if __name__ == "__main__":
    unittest.main()
