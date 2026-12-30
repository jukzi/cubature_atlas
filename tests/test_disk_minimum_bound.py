"""The published positive inside disk lower bound applies only to PI."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from family_search import admissible_lower_bound, PI


class DiskMinimumBoundTests(unittest.TestCase):
    def test_degree_six_inside_obstruction(self):
        count, why = admissible_lower_bound(PI, "disk", 6, "PI")
        self.assertEqual(count, 11)
        self.assertIn("Easwaran", why)
        self.assertEqual(admissible_lower_bound(PI, "disk", 6, "PO")[0], 10)
        self.assertNotIn("Easwaran", admissible_lower_bound(PI, "disk", 6, "NI")[1])
        self.assertNotIn("Easwaran", admissible_lower_bound(PI, "disk", 5, "PI")[1])
        self.assertGreaterEqual(admissible_lower_bound(PI, "disk", 7, "PI")[0], 11)


if __name__ == "__main__":
    unittest.main()
