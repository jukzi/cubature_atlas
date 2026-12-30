"""Check degree-eight moment targets and rejection of bad fits."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import sphere3_design9 as design


class DesignTargets(unittest.TestCase):
    def test_moments(self):
        moments = dict(zip(map(tuple, design.E), design.b))
        self.assertEqual(len(moments), 165)
        self.assertEqual(moments[7, 1, 0, 0], 0)
        self.assertAlmostEqual(moments[8, 0, 0, 0], 7 / 128)
        self.assertAlmostEqual(moments[2, 2, 2, 2], 1 / 1920)

    def test_insufficient_pairs(self):
        self.assertIsNone(design.solve(2, 71))
