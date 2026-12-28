"""Regression for the exact degree-nine 48-node ball witness."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import ball_d5d_proof as d5
import ball_d5d_48
from rule_io import dumps_rule
import verify_rigorous as vr


class D5dProofTests(unittest.TestCase):
    def exact_stored(self):
        r=ball_d5d_48.rule()
        # Decimal storage, not exact binary float fractions.
        return [[F(str(x)) for x in p] for p in r["nodes"]], [F(str(w)) for w in r["weights"]]

    def test_exact_construction_and_default_strict_dispatch(self):
        A,B,t3,t,w=d5.parameters()
        self.assertEqual(t3,F(9,11))
        self.assertEqual(len(set(t)),4)
        self.assertTrue(all(0<x<1 for x in t))
        self.assertTrue(all(x>0 for x in w))
        self.assertEqual(len(d5.witness()),48)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"CA-B3-09-48-PI-MPC.json"
            path.write_text(dumps_rule(ball_d5d_48.rule()))
            result=vr.check_rule(path)
        self.assertEqual(vr.verdict(result),(True,True))
        self.assertEqual(result["exist"]["mode"],d5.MODE)
        self.assertEqual(result["exist"]["quality_proved"],"PI")
        self.assertLess(result["stored"]["res_bound"],1e-14)
        self.assertLess(result["exist"]["dist"],1e-12)

    def test_permutation_and_independent_decimal_residual(self):
        X,W=self.exact_stored()
        stored,exist=d5.prove(9,X[::-1],W[::-1])
        self.assertTrue(exist["proved"])
        self.assertTrue(stored["res_ok"])
        # A tiny coordinate change still matches the fixed witness, but
        # must increase the independently computed stored-number residual.
        X[0][0]+=F(1,10**13)
        changed,_=d5.prove(9,X,W)
        self.assertGreater(changed["res_bound"],stored["res_bound"])

    def test_wrong_orbit_weight_duplicate_and_degree_rejected(self):
        X,W=self.exact_stored()
        self.assertIsNone(d5.prove(8,X,W))
        bad=[p[:] for p in X]
        bad[0][0]+=F(1,10**6)
        self.assertIsNone(d5.prove(9,bad,W))
        bad=[p[:] for p in X]
        bad[0]=bad[1][:]
        self.assertIsNone(d5.prove(9,bad,W))
        bad=[p[:] for p in X]
        bad[0]=bad[0][:2]
        self.assertIsNone(d5.prove(9,bad,W))
        badw=W[:]
        badw[0]+=F(1,10**6)
        self.assertIsNone(d5.prove(9,X,badw))
        badw=W[:];badw[0]=-badw[0]
        self.assertIsNone(d5.prove(9,X,badw))


if __name__=="__main__":
    unittest.main()
