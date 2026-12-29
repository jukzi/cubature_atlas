"""Prove a rounded disk rule without changing its published tuples."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_disk as vd
import verify_rigorous as vr


class NearbyDiskProof(unittest.TestCase):
    def setUp(self):
        vd.bind(vr)
        self.X = [[F(0), F(0)]]
        self.W = [F("3.141592653590")]
        self.V = [F("3.14159265358979323846264338327950288")]

    def test_rounding_centre_certified(self):
        st, ex = vd.check_nearby(1, self.X, self.W, self.X, self.V)
        self.assertEqual(vr.verdict(dict(stored=st, exist=ex, quality="PI")), (True, True))
        self.assertGreaterEqual(F(ex["dist"]), abs(self.W[0]-self.V[0]))
        self.assertLessEqual(ex["dist"], vd.RES_TOL)

    def test_distant_centre_rejected(self):
        st, ex = vd.check_nearby(1, self.X, self.W, [[F(1,10), F(0)]], self.V)
        self.assertTrue(st["res_ok"])
        self.assertFalse(ex["proved"])
        self.assertIn("too far", ex["reason"])

    def test_original_moment_failure_not_hidden(self):
        st, ex = vd.check_nearby(1, self.X, [F(3)], self.X, self.V)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])

    def test_bad_witness_proof_not_trusted(self):
        with patch.object(vd, "prove_disk",
                          return_value=({"res_ok": False}, {"proved": False})):
            st, ex = vd.check_nearby(1, self.X, self.W, self.X, self.V)
        self.assertTrue(st["res_ok"])
        self.assertFalse(ex["proved"])

    def test_wrong_rule_metadata_and_paths_rejected(self):
        raw = json.dumps(dict(domain="disk", dimension=2, degree=3,
                              points=1, quality="PI", nodes=[[0,0,3.141592653589793]]))
        with patch.object(vr, "ROOT", "/tmp/atlas-proof-test"), patch("builtins.open", mock_open(read_data=raw)):
            original = "/tmp/atlas-proof-test/rules/r.json"
            r = dict(domain="disk", dimension=2, degree=1, points=1, quality="PI",
                     proof_witness="rules/w.json")
            with self.assertRaisesRegex(ValueError, "degree"):
                vr.disk_witness(original, r)
            r["proof_witness"] = "rules/../w.json"
            with self.assertRaisesRegex(ValueError, "path"):
                vr.disk_witness(original, r)


if __name__ == "__main__":
    unittest.main()
