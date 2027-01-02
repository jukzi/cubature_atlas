"""The Xu lower bound is restricted to positive, full D3 facet rules."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import family_search as search
import search_plan


class TriangleBoundaryBoundTests(unittest.TestCase):
    def test_both_boundary_families_odd_and_even(self):
        expected = (6, 6, 10, 10, 15, 16, 21, 22, 28, 30, 36, 38)
        for family in search.BOUNDARY:
            for degree, minimum in enumerate(expected, 1):
                with self.subTest(family=family, degree=degree):
                    count, reason = search.admissible_lower_bound(family, "triangle", degree, "PI")
                    self.assertEqual(count, minimum)
                    self.assertIn("Xu", reason)

    def test_other_quality_families_and_domains_unchanged(self):
        for family, domain, quality in (
                (search.PI, "triangle", "PI"),
                ("minimal_fully_symmetric", "triangle", "PI"),
                (search.BOUNDARY[0], "triangle", "PO"),
                (search.BOUNDARY[0], "triangle", "NI"),
                (search.BOUNDARY[0], "triangle", "NO"),
                (search.BOUNDARY[0], "square", "PI")):
            with self.subTest(family=family, domain=domain, quality=quality):
                _, reason = search.admissible_lower_bound(family, domain, 7, quality)
                self.assertNotIn("Xu triangle boundary", reason)

    def test_facet_degree_guard(self):
        with patch.object(search.boundary_check, "facet_degree", return_value=7):
            count, reason = search.admissible_lower_bound(search.BOUNDARY[0], "triangle", 7, "PI")
        self.assertLess(count, 21)
        self.assertNotIn("Xu", reason)

    def test_planner_receives_proven_floor(self):
        self.assertEqual(search_plan.lower_bound("boundary-collocated", "triangle", 7), 21)
        self.assertEqual(search_plan.lower_bound("boundary-collocated", "triangle", 8), 22)


if __name__ == "__main__":
    unittest.main()
