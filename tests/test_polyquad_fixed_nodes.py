"""Rigorous fixed-node moment proofs; no dependency on upstream Polyquad."""
import json
import sys
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import verify_rigorous as vr


class TestFixedNodeProof(unittest.TestCase):
    def test_exact_triangle_exterior_negative_rule(self):
        x = [[F(1), F(0)], [F(0), F(1)], [F(1), F(1)]]
        w = [F(1, 3), F(1, 3), F(-1, 6)]
        r = vr.fixed_node_proof("triangle", 1, x, w)
        self.assertTrue(r["proved"])
        self.assertEqual(r["quality_proved"], "NO")
        self.assertLess(r["dist"], 1e-12)

    def test_exact_square_positive_interior_rule(self):
        x = [[F(-1), F(-1)], [F(1), F(-1)], [F(0), F(1)]]
        w = [F(1), F(1), F(2)]
        r = vr.fixed_node_proof("square", 1, x, w)
        self.assertTrue(r["proved"])
        self.assertEqual(r["quality_proved"], "PI")
        self.assertLess(r["dist"], 1e-12)

    def test_singular_system(self):
        x = [[F(0), F(0)]] * 3
        r = vr.fixed_node_proof("triangle", 1, x, [F(1, 6)] * 3)
        self.assertFalse(r["proved"])

    def test_wrong_rule_rejected_by_stored_check(self):
        x = [[F(-1), F(-1)], [F(1), F(-1)], [F(0), F(1)]]
        w = [F(1), F(1), F(3)]
        self.assertFalse(vr.stored_check("square", 1, x, w)["res_ok"])

    def test_shifted_pyramid_moments(self):
        self.assertEqual(vr.pyramid.shifted_legendre_integral(0, 0, 0), F(4, 3))
        self.assertEqual(vr.pyramid.shifted_legendre_integral(0, 0, 1), F(-2, 3))
        self.assertEqual(vr.pyramid.shifted_legendre_integral(0, 0, 3), 0)

    def test_driver_polyquad(self):
        for domain in ("triangle", "square", "tetra", "cube", "pyramid"):
            paths = [p for p in (ROOT / "rules" / "polyquad" / domain).glob("*.json")
                     if json.loads(p.read_text())["degree"] == 10]
            if not paths:
                continue
            r = vr.check_rule(str(paths[0]))
            self.assertEqual(vr.verdict(r), (True, True))
            self.assertEqual(r["exist"]["mode"], "fixed-nodes-legendre")


if __name__ == "__main__":
    unittest.main()
