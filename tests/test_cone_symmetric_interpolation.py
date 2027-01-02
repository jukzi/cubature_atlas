"""Cone D2 complete-polynomial character counts and numerical dispatch."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'tools'))
import cone_symmetric_interpolation as solver


class ConeSymmetricInterpolationTests(unittest.TestCase):
    def test_exact_parity_layout_counts_and_generic_rank(self):
        for degree, counts in ((2, (2,1,1,1)), (3, (0,3,3,2)),
                               (4, (3,3,3,5)), (5, (0,6,6,8))):
            with self.subTest(degree=degree):
                self.assertEqual(solver.layout(degree), counts)
                model = solver.OrbitLayout(degree)
                self.assertEqual(model.n, solver.interp.space_dimension('cone',degree))
                # Generic shapes must have actual, not merely dimension-count, full rank.
                v = np.random.default_rng(42).uniform(-1.5, 1.5, model.parameters[-1])
                x = model.nodes(v)
                self.assertGreater(solver.atlas.margin('cone', x), 0)
                self.assertEqual(solver.interp.interpolation_metrics('cone',x,solver.interp.memory_budget())['degree'],degree)

    def test_planner_dispatch(self):
        import search_plan
        for degree in range(2, 6):
            self.assertTrue(search_plan.meaningful('symmetric_interpolation','cone',degree))
            self.assertTrue(search_plan.solver_available('symmetric_interpolation','cone',degree))


if __name__ == '__main__':
    unittest.main()
