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

    def test_batch_accounts_for_coupled_weight_changes(self):
        # Both individual moves preserve total mass but affect the other
        # selected weight. The joint solution transfers both to orbit 2.
        x = np.array([0.3, 0.3, 0.4])
        moves = [(1., "del", i, 12, 4, 1., trial) for i, trial in enumerate([
            np.array([0., 0.4, 0.6]), np.array([0.4, 0., 0.6])])]
        batch, = chain.batch_deletions(moves, x, 0, 8, 2)
        self.assertEqual(batch[2:5], ([0, 1], 24, 8))
        self.assertAlmostEqual(batch[-1][2], 1.0)
        self.assertEqual(chain.batch_deletions(moves, x, 0, 7, 2), [])
        self.assertEqual(chain.batch_deletions([moves[0]] * 2, x, 0, 8, 2), [])

    def test_jacobian_streaming(self):
        basis = chain.AnalyticTetraBasis(7)
        blocks, dim = chain.build_invariant_blocks(bcc.S4_GROUP, basis, 42)
        prob = chain.FastOrbitProblem(basis, blocks, dim)
        orbits, _, _ = bcc.build_bcc_orbits(5)
        x = prob.setup(orbits)
        streamed = prob.jac(x, raw_budget=2 * 4 * 8 * basis.M)
        np.testing.assert_allclose(streamed, prob.jac(x), atol=1e-12)
        direction = np.random.default_rng(42).normal(size=len(x))
        h = 1e-6
        diff = (prob.res(x + h * direction) - prob.res(x - h * direction)) / (2 * h)
        np.testing.assert_allclose(streamed @ direction, diff, rtol=1e-7, atol=1e-8)
