"""Complete moment proofs for highly redundant equal-weight pyramid rules."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import verify_rigorous as vr


class PyramidEqualProofTests(unittest.TestCase):
    def test_wide_system_selects_independent_columns_without_nullspace(self):
        J = np.random.default_rng(42).normal(size=(12, 100))
        with patch.object(vr, "householder_apply", side_effect=AssertionError("wide nullspace")):
            sel = vr.pivot_columns(J, J.shape[0])
        self.assertEqual(len(set(sel)), J.shape[0])
        self.assertEqual(np.linalg.matrix_rank(J[:, sel]), J.shape[0])

    def test_exact_common_weight_is_certified(self):
        path = ROOT / "rules/atlas/asym/equal_weights/pyramid/CA-P3-07-50-PI-EQW.json"
        result = vr.check_rule(str(path))
        self.assertEqual(vr.verdict(result), (True, True))
        ex = result["exist"]
        self.assertTrue(ex["equal_weights_proved"])
        self.assertEqual(ex["basis"], "pyramid-jacobi")
        self.assertEqual(ex["mode"], "equal-pyramid")
        self.assertEqual(ex["equations"], 120)  # includes the constant equation
        self.assertEqual(ex["unknowns"], 3 * 50 + 1)  # no independent weights


if __name__ == "__main__":
    unittest.main()
