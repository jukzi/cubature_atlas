"""Proof and CI invariants for fixed rules."""

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import prepare_pr_rules as prep
import verify_rigorous as vr
from newton_cotes import records, weights
from build_atlas import newton_cotes_residual
from rule_io import dumps_rule


class FixedRuleTests(unittest.TestCase):
    def test_high_order_cancellation(self):
        # The degree-501 weights span more than 140 decimal places.
        rule, = records([500])
        self.assertLess(newton_cotes_residual(dumps_rule(rule), 501), 1e-30)

    def test_signed_grid_and_perturbations(self):
        m = 28
        x = [[Fraction(2*i-m, m)] for i in range(m+1)]
        half = list(weights(m))
        w = half + half[-2::-1]
        stored, proof = vr.newton_cotes_proof(29, x, w)
        self.assertEqual(stored["res_bound"], 0)
        self.assertEqual(proof["quality_proved"], "NI")
        self.assertEqual(proof["dist"], 0)
        w[1] += Fraction(1, 10**8)
        bad, proof = vr.newton_cotes_proof(29, x, w)
        self.assertFalse(bad["res_ok"])
        self.assertFalse(proof["proved"])
        x[0][0] -= 1
        self.assertFalse(vr.newton_cotes_proof(29, x, w)[0]["res_ok"])

    def test_independent_moment_check_rejects_bad_witness(self):
        with patch("newton_cotes.weights", return_value=[Fraction(1, 2)]):
            with self.assertRaises(ArithmeticError):
                vr.newton_cotes_proof(1, [[-1], [1]], [1, 1])

    def test_mixed_update_leaves_literature_untouched(self):
        with tempfile.TemporaryDirectory() as root, patch.object(prep, "ROOT", root), patch.object(vr, "ROOT", root):
            paths = []
            for role in ["literature", "own"]:
                folder = (Path(root) / "rules" / "literature" / "1d" / "gauss_legendre_1814" / "interval"
                          if role == "literature" else Path(root) / "rules" / role / "interval")
                folder.mkdir(parents=True)
                (folder.parent / "family.json").write_text(json.dumps(dict(role=role)))
                path = folder / "test.json"
                path.write_text(json.dumps(dict(id="test", domain="interval", degree=1,
                                                quality="PI", nodes=[[0, 2]])))
                paths.append(path)
            lit, own = paths
            raw = lit.read_bytes()
            self.assertFalse(prep.finalize_rule_metadata(str(lit)))
            args = ["verify_rigorous.py", "--strict", "--update", "--read-only-literature", str(lit), str(own)]
            with patch.object(sys, "argv", args):
                vr.main()
            self.assertEqual(lit.read_bytes(), raw)
            self.assertFalse(lit.with_suffix(".proof").exists())
            self.assertTrue(own.with_suffix(".proof").exists())


if __name__ == "__main__":
    unittest.main()
