"""Unit tests of the domain "disk" (unit disk, id prefix B2)."""

import math
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_atlas
import verify_disk
import verify_rigorous
from atlas_symmetry import disk_maps, rule_symmetry_key


def ring_rule(k):
    """Degree k - 1 rule: k equal weights on the circle of radius r with pi r^2 = ... is not exact; use the 4-point degree 3 rule."""
    r = 1 / math.sqrt(2)
    nodes = [[r * math.cos(math.pi / 2 * j), r * math.sin(math.pi / 2 * j)] for j in range(4)]
    return nodes, [math.pi / 4] * 4


class DiskTests(unittest.TestCase):
    def test_moments(self):
        exps, vals = build_atlas.monomials("disk", 4)
        for t, v in zip(exps.tolist(), vals):
            if t == [0, 0]:
                self.assertAlmostEqual(v, math.pi)
            if t == [2, 0]:
                self.assertAlmostEqual(v, math.pi / 4)
            if t == [4, 0]:
                self.assertAlmostEqual(v, math.pi / 8)
            if t == [2, 2]:
                self.assertAlmostEqual(v, math.pi / 24)

    def test_symmetry_key(self):
        nodes, w = ring_rule(4)
        key = rule_symmetry_key({"domain": "disk", "nodes": nodes, "weights": w})
        self.assertEqual(key, "d4")
        self.assertEqual(len(disk_maps(np.array(nodes), np.array(w), 1e3)), 8)

    def test_proof_of_a_rule(self):
        nodes, w = ring_rule(4)
        Xq = [[Fraction(v) for v in p] for p in nodes]
        Wq = [Fraction(v) for v in w]
        stored, exist = verify_disk.check(3, Xq, Wq)
        self.assertTrue(stored["res_ok"])
        self.assertTrue(exist["proved"])
        self.assertTrue(exist["pos"])

    def test_wrong_rule_is_not_proven(self):
        nodes, w = ring_rule(4)
        Xq = [[Fraction(v) * Fraction(11, 10) for v in p] for p in nodes]
        Wq = [Fraction(v) for v in w]
        stored, exist = verify_disk.check(3, Xq, Wq)
        self.assertFalse(stored["res_ok"])


if __name__ == "__main__":
    unittest.main()
