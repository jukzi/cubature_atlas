"""The domain ball: the solid unit ball in R^3 (volume 4 pi / 3); the domain sphere is its surface."""

import json
import math
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import atlas_symmetry
import ball_proof
import build_atlas
import render_pr_rules
import verify_rigorous

ROOT = Path(__file__).resolve().parents[1]


def lgj_rule(degree):
    """Lebedev rule times the radial Gauss-Jacobi rule (weight r^2), in double precision (SciPy only)."""
    from scipy.integrate import lebedev_rule
    from scipy.special import roots_jacobi
    U, V = lebedev_rule(degree)
    U = np.asarray(U, dtype=float).T
    m = ball_proof.radial_count(degree)
    y, w = roots_jacobi(m, 0.0, 0.5)             # weight (1 + y)^(1/2), t = (1 + y) / 2
    rho = np.sqrt((1 + y) / 2)
    om = w / 2 ** 2.5
    return dict(degree=degree, nodes=np.concatenate([r * U for r in rho]).tolist(),
                weights=np.concatenate([o * np.asarray(V) for o in om]).tolist())


def stroud_sn5_4():
    """Stroud SN:5-4 for n = 3: the centre and the points (r_i, s, s), (0, r_i, s), (0, 0, r_i) with all signs."""
    import itertools
    s = 1 / math.sqrt(7)
    X, W = [[0.0, 0.0, 0.0]], [4 / 25]
    for i in range(3):
        ri = math.sqrt((i + 3) / 7)
        w = 2.0 ** (i - 2) * 7 / ((i + 2) * (i + 3) * 5)
        base = [0.0] * i + [ri] + [s] * (2 - i)
        for sg in itertools.product((1, -1), repeat=3 - i):
            q = list(base)
            for k, sgk in enumerate(sg):
                q[i + k] *= sgk
            X.append(q)
            W.append(w)
    return X, W


def fractions_of(r):
    return [[Fraction(v) for v in p] for p in r["nodes"]], [Fraction(v) for v in r["weights"]]


def octahedron_rule():
    """Degree 3: the six points +-sqrt(3/5) e_i with equal weights V / 6."""
    r = math.sqrt(0.6)
    X = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]])
    return X, np.full(6, 4 * math.pi / 3 / 6)


class BallTests(unittest.TestCase):
    def test_moments(self):
        exps, vals = build_atlas.monomials("ball", 4)
        got = dict(zip(map(tuple, exps.tolist()), vals))
        self.assertAlmostEqual(got[(0, 0, 0)], 4 * math.pi / 3)
        self.assertAlmostEqual(got[(2, 0, 0)], 4 * math.pi / 15)
        self.assertAlmostEqual(got[(4, 0, 0)], 4 * math.pi / 35)
        self.assertAlmostEqual(got[(2, 2, 0)], 4 * math.pi / 105)
        self.assertEqual(got[(1, 0, 0)], 0.0)

    def test_octahedron_degree_three(self):
        X, W = octahedron_rule()
        self.assertLess(build_atlas.moment_residual("ball", 3, X, W), 1e-14)
        self.assertGreater(build_atlas.moment_residual("ball", 4, X, W), 1e-3)

    def test_margin_is_the_distance_to_the_boundary(self):
        X, _ = octahedron_rule()
        self.assertAlmostEqual(build_atlas.margin("ball", X), 1 - math.sqrt(0.6))
        self.assertAlmostEqual(build_atlas.margin("ball", X / math.sqrt(0.6) * 1.01), -0.01)

    def test_symmetry_is_the_octahedral_group(self):
        X, W = octahedron_rule()
        self.assertEqual(len(atlas_symmetry.domain_maps("ball")), 48)
        self.assertEqual(atlas_symmetry.rule_symmetry_key(dict(domain="ball", nodes=X, weights=W)), "full")

    def test_domain_tables(self):
        self.assertEqual(build_atlas.SYM["ball"], "B3")
        self.assertAlmostEqual(build_atlas.VOL["ball"], 4 * math.pi / 3)
        self.assertTrue(build_atlas.ID_RE.match("CA-B3-03-6-PI-LGJ"))

    def test_angle_coordinates_and_domain(self):
        self.assertEqual(render_pr_rules.angle_point("ball", [0.0, 0.0, 1.0]), [0.0, 1.0, 1.0])
        self.assertAlmostEqual(render_pr_rules.angle_point("ball", [0.0, 0.5, 0.0])[0], 0.5)
        self.assertAlmostEqual(render_pr_rules.angle_point("ball", [0.0, 0.5, 0.0])[2], 0.0)
        self.assertTrue(render_pr_rules.in_domain("ball", [0.5, 0.5, 0.5]))
        self.assertFalse(render_pr_rules.in_domain("ball", [0.7, 0.7, 0.7]))

    def test_radial_counts(self):
        self.assertEqual([ball_proof.radial_count(n) for n in (3, 5, 7, 9, 11, 15)], [1, 2, 2, 3, 3, 4])

    def test_proof_of_a_product_rule(self):
        stored, exist = ball_proof.check(7, *fractions_of(lgj_rule(7)))
        self.assertTrue(stored["res_ok"])
        self.assertTrue(exist["proved"])
        self.assertEqual(exist["quality_proved"], "PI")
        self.assertEqual((exist["shells"], exist["directions"]), (2, 26))

    def test_a_perturbed_rule_is_not_accepted(self):
        X, W = fractions_of(lgj_rule(7))
        W[0] += Fraction(1, 10 ** 6)
        stored, exist = ball_proof.check(7, X, W)
        self.assertFalse(stored["res_ok"] and exist.get("proved"))
        stored, exist = ball_proof.check(9, *fractions_of(lgj_rule(7)))
        self.assertFalse(exist.get("proved"))          # wrong number of radial shells for the degree

    def test_generic_proof_of_a_sign_symmetric_rule(self):
        X0, W0 = stroud_sn5_4()
        X = [[Fraction(v) for v in p] for p in X0]
        W = [Fraction(w * 4 * math.pi / 3) for w in W0]
        stored, exist = ball_proof.check(5, X, W)
        self.assertTrue(stored["res_ok"])
        self.assertTrue(exist["proved"])
        self.assertEqual((exist["mode"], exist["orbits"]), ("ball-generic", 4))
        stored, exist = ball_proof.check(6, X, W)           # exact only to degree 5
        self.assertFalse(stored["res_ok"] and exist["proved"])

    def test_ico_proof_of_konyaev_rule(self):
        # closed formulas of Konyaev (1977), rule 1 for the ball, in double precision
        V, C, _ = ball_proof.ico_vertices()
        r31 = math.sqrt(31)
        rho = [math.sqrt(81 - 6 * r31) / 11, math.sqrt(81 + 6 * r31) / 11, 3 / math.sqrt(11)]
        a = [(491691 + 54101 * r31) / 21092400, (491691 - 54101 * r31) / 21092400]
        a0 = 2096 / 42525
        c = (1 - a0 - 12 * (a[0] + a[1])) / 20
        X = [[0.0, 0.0, 0.0]] + [list(rho[0] * v) for v in V] + [list(rho[1] * v) for v in V] + [list(rho[2] * v) for v in C]
        W = [a0] + [a[0]] * 12 + [a[1]] * 12 + [c] * 20
        vol = 4 * math.pi / 3
        Xq = [[Fraction(v) for v in p] for p in X]
        Wq = [Fraction(w * vol) for w in W]
        stored, exist = ball_proof.check(9, Xq, Wq)
        self.assertTrue(stored["res_ok"])
        self.assertEqual((exist["proved"], exist["mode"]), (True, "ball-ico"))
        Wq[1] += Fraction(1, 10 ** 6)
        stored, exist = ball_proof.check(9, Xq, Wq)
        self.assertFalse(stored["res_ok"] and exist["proved"])

    def test_central_and_asymmetric_generic_proof(self):
        # six nodes of a regular octahedron plus its centre are centrally symmetric; a rotated copy is not sign symmetric
        X0, W0 = stroud_sn5_4()
        c, s_ = math.cos(0.3), math.sin(0.3)
        R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        X = [[Fraction(v) for v in R @ np.array(p)] for p in X0]
        W = [Fraction(w * 4 * math.pi / 3) for w in W0]
        stored, exist = ball_proof.check(5, X, W)
        self.assertTrue(stored["res_ok"])
        self.assertEqual(exist["mode"], "ball-generic")

    def test_exact_moments_are_normalised(self):
        got = dict(ball_proof.moments(4))
        self.assertEqual(got[(0, 0, 0)], 1)
        self.assertEqual(got[(2, 0, 0)], Fraction(1, 5))
        self.assertEqual(got[(2, 2, 0)], Fraction(1, 35))


if __name__ == "__main__":
    unittest.main()
