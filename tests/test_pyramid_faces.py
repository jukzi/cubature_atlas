"""Proofs for pyramid rules with nodes on (or within rounding of) a slanted face."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import verify_rigorous as vr

Z = 0.25 - 2.0 ** -54      # 5.6e-17 inside: far less than the width of any proof box

# Degree-1 rules with equal weights: the horizontal coordinates add up to 0 and every node has z = 1/4,
# the centroid. The first entry lists the nodes on a slanted face or edge.
RULES = {
    "edge, full symmetry": ([(x, y, Z) for x in (.75, -.75) for y in (.75, -.75)], []),
    "face, full symmetry": ([(.75, 0., Z), (-.75, 0., Z), (0., .75, Z), (0., -.75, Z)], []),
    "edge, rotations only": ([(.75, .75, Z), (-.75, .75, Z), (-.75, -.75, Z), (.75, -.75, Z)],
                             [(.5, .125, .25), (-.125, .5, .25), (-.5, -.125, .25), (.125, -.5, .25)]),
    "face, no symmetry": ([(.75, .3125, Z)], [(-.5, -.125, .25), (-.25, -.1875, .25)]),
    "face y < 0, no symmetry": ([(.3125, -.75, Z)], [(-.125, .5, .25), (-.1875, .25, .25)]),
    "edge, no symmetry": ([(.75, -.75, Z)], [(-.5, .3125, .25), (-.25, .4375, .25)]),
}


def rule(name):
    on, off = RULES[name]
    X = [list(p) for p in on + off]
    return X, [4 / 3 / len(X)] * len(X)


class PyramidFaces(unittest.TestCase):
    def params(self, name, tol):
        X, W = rule(name)
        sp = vr.sym_param("pyramid", 1, X, W, zero_tol=tol)
        if "no symmetry" in name:
            self.assertIsNone(sp)
            return vr.full_param("pyramid", 1, X, W, [[Fraction(v) for v in p] for p in X], tol)
        return sp[0]

    def test_nodes_stay_on_the_face_for_all_parameters(self):
        rng = np.random.default_rng(0)
        for name, (on, _) in RULES.items():
            with self.subTest(name):
                free, par = self.params(name, 0.0), self.params(name, 1e-12)
                lost = 2 if name in ("edge, rotations only", "edge, no symmetry") else 1
                self.assertEqual(len(par.u0), len(free.u0) - lost)
                self.assertEqual(set(par.widx) | set(par.kidx[par.kidx >= 0]), set(range(len(par.u0))))
                for _ in range(5):
                    u = par.u0 + rng.uniform(-.01, .01, len(par.u0))
                    x = vr.exact_coords(par, u)
                    faces = [sum(1 - p[2] == abs(p[c]) for c in (0, 1)) for p in x]
                    self.assertEqual(sum(f == (2 if "edge" in name else 1) for f in faces), len(on))
                    # the float boxes used for the basis enclosures contain the exact coordinates
                    _, _, c0, cr = par.points(u, np.zeros(len(u)))
                    for p, c, h in zip(x, c0, cr):
                        for v, m, r in zip(p, c, h):
                            self.assertLessEqual(abs(v - Fraction(float(m))), Fraction(float(r)))

    def test_only_the_boundary_proof_succeeds(self):
        for name in RULES:
            for basis in (False, True):
                with self.subTest(name, basis=basis):
                    X, W = rule(name)
                    Xq = [[Fraction(v) for v in p] for p in X]
                    first = vr.prove("pyramid", 1, X, W, Xq, 0.0, pyramid_basis=basis)
                    self.assertTrue(first["proved"] and first["pos"])
                    self.assertFalse(first["inside"] or first["outside"])
                    Xs, moved = vr.snap("pyramid", X)
                    self.assertTrue(0 < moved < 1e-14)
                    last = vr.prove("pyramid", 1, Xs, W, Xq, 1e-12, pyramid_basis=basis)
                    self.assertEqual((last["proved"], last["quality_proved"]), (True, "PI"))

    def test_check_rule_reports_the_boundary_proof(self):
        X, W = rule("edge, full symmetry")
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "rule.json"
            path.write_text(json.dumps(dict(id="test", domain="pyramid", degree=1, quality="PI",
                                            nodes=[x + [w] for x, w in zip(X, W)])), encoding="utf8")
            res = vr.check_rule(str(path))
        self.assertEqual(vr.verdict(res), (True, True))
        self.assertLess(res["exist"]["snapped"], 1e-14)
        self.assertGreaterEqual(res["exist"]["dist"], res["exist"]["snapped"])

    def test_nodes_farther_from_the_face_are_left_alone(self):
        for gap in (1e-9, -1e-9):
            self.assertEqual(vr.snap("pyramid", [[.75, .5, .25 - gap]])[1], 0)
            self.assertEqual(vr.pyramid_faces([.75, .5, .25 - gap], 1e-12), [])
        # the axis: at the apex z = 1 is a fixed coordinate already
        self.assertEqual(vr.pyramid_faces([0., 0., 1.], 1e-12), [])

    def test_inside_decision_of_a_free_node(self):
        def inside(x, h):
            par = vr.full_param("pyramid", 1, [x], [1.])
            return vr.quality_over_box(par, par.u0, np.full(len(par.u0), h))[2:]
        self.assertEqual(inside([.5, .25, .25], 1e-3), (True, False))
        self.assertEqual(inside([.5, .25, .4995], 1e-3), (False, False))
        self.assertEqual(inside([.5, .25, .0005], 1e-3), (False, False))
        self.assertEqual(inside([-.5, .25, .51], 1e-3), (False, True))


if __name__ == "__main__":
    unittest.main()
