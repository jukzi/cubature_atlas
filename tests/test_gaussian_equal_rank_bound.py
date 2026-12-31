"""Small exact regression for Gaussian equal-weight cardinality bounds."""
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from gaussian_equal_rank_bound import certified_bound


class GaussianEqualRankBoundTests(unittest.TestCase):
    def test_degree_twelve_and_thirteen(self):
        for d, minimum in [(2, 4472), (3, 9337), (4, 17538)]:
            with self.subTest(dimension=d):
                self.assertEqual(certified_bound(d, 12), minimum)
                self.assertEqual(certified_bound(d, 13), minimum)

    def test_bound_below_known_plane_rules(self):
        for degree, count in [(3, 4), (5, 13), (7, 55),
                              (9, 225), (11, 1156)]:
            self.assertLessEqual(certified_bound(2, degree), count)

    def test_higher_degree(self):
        self.assertEqual(certified_bound(4, 14), 110030)


if __name__ == "__main__":
    unittest.main()
