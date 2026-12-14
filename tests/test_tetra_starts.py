"""Starting weights for symmetric tetrahedral searches."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import tetra_bcc_s4 as bcc
import tetra_orbit_chain as chain


class TetraStartTests(unittest.TestCase):
    def test_shell_blend(self):
        basis = chain.AnalyticTetraBasis(7)
        blocks, dim = chain.build_invariant_blocks(bcc.S4_GROUP, basis, 42)
        prob = chain.FastOrbitProblem(basis, blocks, dim)
        orbits, _, _ = bcc.build_bcc_orbits(5)
        x = prob.setup(orbits)
        nq = prob.off[-1]
        x[nq:] = 1 / (6 * prob.size.sum())
        y = chain.shell_weight_start(prob, x)
        np.testing.assert_array_equal(x[:nq], y[:nq])
        self.assertAlmostEqual(prob.size @ y[nq:], 1 / 6)
        self.assertTrue(np.all(y[nq:] > 0))
        self.assertLess(np.linalg.norm(prob.res(y)), np.linalg.norm(prob.res(x)))

    def test_interior_margin_only_applies_to_coordinates(self):
        basis = chain.AnalyticTetraBasis(5)
        blocks, dim = chain.build_invariant_blocks(bcc.S4_GROUP, basis, 42)
        prob = chain.FastOrbitProblem(basis, blocks, dim)
        orbits, _, _ = bcc.build_bcc_orbits(5)
        x = prob.setup(orbits)
        nq = prob.off[-1]
        x[0] = 0
        x[1] = 1
        y, _ = chain.solve_lm_scaled(prob, x, max_iter=0, margin=0.01)
        np.testing.assert_array_equal(y[:2], [0.01, 0.99])
        np.testing.assert_array_equal(y[nq:], x[nq:])
