import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import import_williams_2020


class WilliamsTest(unittest.TestCase):
    def test_counts_and_degrees(self):
        got = {r["degree"]: r["points"] for r in import_williams_2020.rules()}
        self.assertEqual(got, {1: 1, 2: 5, 3: 15, 5: 35, 6: 70, 8: 126})

    def test_all_fully_symmetric_pi(self):
        for r in import_williams_2020.rules():
            self.assertEqual(r["symmetry"], "full")
            self.assertEqual(r["quality"], "PI")


if __name__ == "__main__":
    unittest.main()
