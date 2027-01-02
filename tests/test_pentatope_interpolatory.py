"""Strict linear proof for fixed rational simplex nodes."""
from fractions import Fraction as F
import unittest
from unittest.mock import patch
import json
from pathlib import Path
import sys
import flint

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"code")]
from pentatope_interpolatory_proof import prove_interpolatory

class PentatopeInterpolatoryTests(unittest.TestCase):
    def test_exact_linear_rule(self):
        points = [tuple(F(1,2) if i == j else F(1,8) for j in range(4))
                  for i in range(5)]
        weights = [F(1,120)]*5
        # The fifth coordinate is also a permutation of (1/2,1/8,...).
        precision = flint.ctx.prec
        ex = prove_interpolatory(1, points, weights)
        self.assertEqual(flint.ctx.prec, precision)
        self.assertTrue(ex['proved'])
        self.assertTrue(ex['pos'])
        self.assertLess(ex['dist'], 1e-12)

    def test_stock_degree_four(self):
        from verify_4d import stored_residual
        rule = json.loads((ROOT/"rules/atlas/asym/interpolation/pentatope/"
                           "CA-T4-04-70-PI-INTP.json").read_text(), parse_float=F)
        x = [r[:4] for r in rule["nodes"]]
        w = [r[4] for r in rule["nodes"]]
        ex = prove_interpolatory(4, x, w)
        self.assertTrue(ex["proved"])
        self.assertTrue(ex["pos"])
        self.assertLess(ex["dist"], 1e-12)
        self.assertLess(stored_residual("pentatope", 4, x, w), F(1,10**11))

    def test_singular_or_wrong_weights(self):
        points = [(F(i+1, 100), F(1,10), F(1,10), F(1,10)) for i in range(5)]
        self.assertIsNone(prove_interpolatory(1, points, [F(1,120)]*5))
        points = [tuple(F(1,2) if i == j else F(1,8) for j in range(4))
                  for i in range(5)]
        self.assertIsNone(prove_interpolatory(1, points, [F(1,100)]*5))

    def test_workspace_guard_falls_back(self):
        points = [tuple(F(1,2) if i == j else F(1,8) for j in range(4))
                  for i in range(5)]
        with patch("add_interpolation.memory_budget", return_value=1):
            self.assertIsNone(prove_interpolatory(1, points, [F(1,120)]*5))
