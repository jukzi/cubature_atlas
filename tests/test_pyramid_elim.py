"""Tests for the pyramid node elimination (code/pyramid_elim.py)."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas
import pyramid
import pyramid_elim as pe
from rule_io import load_rule


def random_rule(group, rng):
    types = "CADG" if group == "C4v" else "CGG"
    X = rng.uniform(.1, .8, (len(types), 3))
    for t, x in zip(types, X):
        if t == "C":
            x[:2] = 0
        elif t == "A":
            x[1] = 0
        elif t == "D":
            x[1] = x[0]
    return pe.Rule(group, types, X, rng.uniform(.1, 1, len(types)))


class PyramidElimination(unittest.TestCase):
    def test_equations_are_the_moments_of_all_monomials(self):
        """A rule solves the invariant equations iff it integrates every monomial (checked by solving for weights)."""
        n = 4
        rng = np.random.default_rng(2)
        for group in pe.SIZE:
            solver = pe.Solver(n, group, 1e-9)
            r = pe.Rule(group, ["G"] * (3 * solver.M), rng.uniform(-.9, .9, (3 * solver.M, 3)) * [1, 1, .5] + [0, 0, .5],
                        np.ones(3 * solver.M))
            f = solver.basis(r.X, False) * r.size()
            self.assertEqual(np.linalg.matrix_rank(f), solver.M)
            r.w = np.linalg.lstsq(f, solver.basis.rhs, rcond=None)[0]
            A = np.array(r.nodes())
            for t in np.ndindex(n + 1, n + 1, n + 1):
                if sum(t) <= n:
                    self.assertAlmostEqual(float(np.prod(A[:, :3] ** np.array(t), axis=1) @ A[:, 3]),
                                           float(pyramid.moment(*t)), places=11)

    def test_jacobian_matches_differences(self):
        rng = np.random.default_rng(0)
        h = 1e-6
        for group in pe.SIZE:
            solver = pe.Solver(7, group, 1e-9)
            r = random_rule(group, rng)
            _, J, orb, co = solver.system(r)
            for q in range(len(orb)):
                val = []
                for s in (h, -h):
                    p, t = solver.apply(r, orb, co, s * (np.arange(len(orb)) == q), np.ones(len(orb)))
                    self.assertEqual(t, 1.0)
                    val.append(solver.residual(p))
                np.testing.assert_allclose((val[0] - val[1]) / (2 * h), J[:, q], atol=1e-6)

    def test_orbits_round_trip(self):
        rng = np.random.default_rng(1)
        for group in pe.SIZE:
            r = random_rule(group, rng)
            nodes = r.nodes()
            self.assertEqual(len(nodes), r.points())
            q = pe.from_nodes(nodes, group)
            self.assertEqual((sorted(q.typ), q.points()), (sorted(r.typ), r.points()))
            np.testing.assert_allclose(sorted(q.nodes()), sorted(nodes), atol=1e-12)
        with self.assertRaises(ValueError):
            pe.from_nodes([[.1, .2, .3, 1.]], "C4")

    def test_steps_stay_inside(self):
        rng = np.random.default_rng(3)
        solver = pe.Solver(3, "C4v", 1e-7)
        r = random_rule("C4v", rng)
        _, _, orb, co = solver.system(r)
        for _ in range(20):
            q, t = solver.apply(r, orb, co, rng.normal(size=len(orb)) * 1e3, solver.scale(r, orb, co))
            self.assertLess(t, 1)
            A = np.array(q.nodes())
            self.assertGreater(build_atlas.margin("pyramid", A[:, :3]), 0)
            self.assertGreater(A[:, 3].min(), 0)

    def test_elimination_removes_nodes(self):
        start = sorted((ROOT / "rules/literature/3d/diallo_worku_2026/pyramid").glob("CA-P3-07-*.json"))[0]
        for group, tag in (("C4v", "MSYM"), ("C4", "MPC")):
            with tempfile.TemporaryDirectory() as tmp:
                pe.main([str(start), "--degree", "5", "--group", group, "--out", tmp, "--time-limit", "20"])
                files = list(Path(tmp).glob("*.json"))
                self.assertEqual(len(files), 1)
                rule = load_rule(files[0])
            X, W = np.array(rule["nodes"]), np.array(rule["weights"])
            self.assertTrue(rule["id"].endswith("-PI-" + tag))
            self.assertLess(len(W), load_rule(start)["points"])
            self.assertLess(build_atlas.moment_residual("pyramid", 5, X, W), 1e-13)

    def test_collapsed_orbit_moves_onto_the_axis(self):
        """An orbit very close to the axis is replaced by one axis node at almost no cost."""
        start = load_rule(sorted((ROOT / "rules/literature/3d/diallo_worku_2026/pyramid").glob("CA-P3-07-*.json"))[0])
        for group in ("C4v", "C4"):
            r = pe.from_nodes([list(x) + [w] for x, w in zip(start["nodes"], start["weights"])], group)
            o = r.typ.index("C")
            r.typ[o] = "A" if group == "C4v" else "G"
            r.X[o, 0] = 1e-9
            r.w[o] /= 4
            solver = pe.Solver(5, group, 1e-7)
            best = min(solver.candidates(r, "axis")[0], key=lambda c: c[0])
            self.assertEqual((best[1], best[3], best[4]), (3, o, "C"))
            self.assertLess(best[0], 1e-6)
            q, val = solver.solve(pe.demote(r, o, "C"), 40)
            self.assertLess(val, 1e-13)
            self.assertEqual(q.points(), start["points"])


if __name__ == "__main__":
    unittest.main()
