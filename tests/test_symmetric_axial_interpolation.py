"""Full symmetry imposes exact polynomial character constraints."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'tools'))
import symmetric_axial_interpolation as solver


class AxialInterpolationCharacters(unittest.TestCase):
    def test_degree_layouts(self):
        for domain, q, counts in [
            ('prism', 3, [0, 1, 0, 2, 1, 0]),
            ('prism', 4, [0, 1, 3, 2, 0, 1]),
            ('prism', 5, [0, 1, 0, 5, 2, 1]),
            ('prism', 6, [1, 1, 3, 5, 1, 3]),
            ('pyramid', 4, [3, 3, 3, 1]),
            ('pyramid', 6, [4, 6, 6, 4]),
        ]:
            with self.subTest(domain=domain, degree=q):
                self.assertEqual(solver.layouts(domain, q), [counts])
                F, target = solver.chars(domain, q)
                np.testing.assert_array_equal(F @ counts, target)

    def test_planner_excludes_obstructions_and_dispatches_supported_layouts(self):
        import search_plan
        for degree in (1, 3, 5, 7, 9, 19):
            self.assertFalse(search_plan.meaningful('symmetric_interpolation', 'pyramid', degree))
        for degree in (1, 7, 13, 19):
            self.assertFalse(search_plan.meaningful('symmetric_interpolation', 'prism', degree))
        for domain, degree in [('pyramid', 4), ('pyramid', 6), ('prism', 3), ('prism', 6)]:
            self.assertTrue(search_plan.meaningful('symmetric_interpolation', domain, degree))
            self.assertTrue(search_plan.solver_available('symmetric_interpolation', domain, degree))

    def test_obstructions(self):
        for degree in (1, 3, 5, 7):
            self.assertEqual(solver.layouts('pyramid', degree), [])
        for degree in (1, 7):
            self.assertEqual(solver.layouts('prism', degree), [])
        for degree in (1, 7, 13, 19):
            _, target = solver.chars('prism', degree)
            self.assertEqual(min(target), -1)


if __name__ == '__main__':
    unittest.main()
