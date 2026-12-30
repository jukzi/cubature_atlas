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
import verify_rigorous
import verify_sphere
from fractions import Fraction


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
        h = render_pr_rules.QSC_H
        self.assertAlmostEqual(render_pr_rules.angle_point("sphere", [0.0, 0.0, 1.0])[1], 2 * h)
        self.assertAlmostEqual(render_pr_rules.angle_point("sphere", [0.0, 1.0, 0.0])[0], h)
        self.assertTrue(render_pr_rules.in_domain("sphere", [0.0, 0.6, 0.8]))
        self.assertFalse(render_pr_rules.in_domain("sphere", [0.0, 0.6, 0.9]))

    def prove(self, n, X, W):
        verify_sphere.bind(verify_rigorous)
        return verify_sphere.check(n, [[Fraction(float(v)) for v in p] for p in X], [Fraction(float(w)) for w in W])

    def test_proof_of_the_octahedron_and_the_cube_vertices(self):
        X, W = octahedron()
        stored, exist = self.prove(3, X, W)
        self.assertTrue(stored["res_ok"])
        self.assertTrue(exist["proved"])
        self.assertEqual(exist["quality_proved"], "PI")
        self.assertEqual(exist["mode"], "sym48")
        V = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float) / math.sqrt(3.0)
        stored, exist = self.prove(3, V, np.full(8, 4 * math.pi / 8))
        self.assertTrue(stored["res_ok"] and exist["proved"])

    def test_proof_without_symmetry(self):
        rng = np.random.default_rng(3)
        # a rule that is exact to degree 2: the regular tetrahedron in a generic position (no signed-permutation symmetry)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        X = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) / math.sqrt(3.0)
        stored, exist = self.prove(2, X @ q.T, np.full(4, math.pi))
        self.assertTrue(stored["res_ok"])
        self.assertTrue(exist["proved"])
        self.assertEqual(exist["mode"], "full")

    def test_a_wrong_rule_is_not_accepted(self):
        X, W = octahedron()
        stored, exist = self.prove(4, X, W)           # exact only to degree 3
        self.assertFalse(stored["res_ok"])
        self.assertFalse(exist["proved"])

    def test_spherical_harmonics_match_scipy(self):
        from scipy.special import sph_harm_y
        verify_sphere.bind(verify_rigorous)
        rng = np.random.default_rng(5)
        P = rng.normal(size=(5, 3))
        P /= np.linalg.norm(P, axis=1)[:, None]
        E = 55
        coords = [[int(round(float(v) * 2 ** E)) for v in P[:, a]] for a in range(3)]
        H = verify_sphere.Harmonics(6, coords, E, np.arange(5))
        for m in range(7):
            Y = H.column(m)
            for l in range(m, 7):
                ref = sph_harm_y(l, m, np.arccos(P[:, 2]), np.arctan2(P[:, 1], P[:, 0]))
                for part, vals in ((Y[0], ref.real), (Y[1], ref.imag)):
                    self.assertTrue(np.all(part[0][l - m] <= vals + 1e-13))
                    self.assertTrue(np.all(part[1][l - m] >= vals - 1e-13))


if __name__ == "__main__":
    unittest.main()
