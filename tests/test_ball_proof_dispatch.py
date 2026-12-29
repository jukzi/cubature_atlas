"""Regression for preferring rigorous exact-symmetry proofs on large ball fits."""
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import ball_proof
import ball_cartesian_proof as cart
import ball_oh_proof as oh
import verify_rigorous as vr


def axes(rotated=False):
    a=Fraction(str(math.sqrt(3/5)))
    if rotated:
        # Exact rational rotation of the stored representatives; the
        # input has exact antipodal pairs but not signed permutations.
        P=[(3*a/5,4*a/5,0),(-4*a/5,3*a/5,0),(0,0,a)]
    else:
        P=[(a,0,0),(0,a,0),(0,0,a)]
    X=[tuple(s*t for t in p) for p in P for s in (-1,1)]
    W=[Fraction(4*math.pi/18)]*len(X)
    return X,W


class BallProofDispatchTests(unittest.TestCase):
    def assert_proved(self,result,mode):
        stored,exist=result
        self.assertEqual(vr.verdict(dict(stored=stored,exist=exist,quality="PI")),(True,True))
        self.assertEqual(exist["mode"],mode)

    def test_large_exact_full_rule_uses_invariants_before_generic(self):
        X,W=axes()
        self.assertIsNotNone(oh.exact_orbits(X,W))
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_DEGREE",0), \
             patch.object(ball_proof,"ball_product_proof",return_value=({},dict(proved=False))), \
             patch.object(ball_proof,"ball_generic_proof",side_effect=AssertionError("unexpected generic route")), \
             patch.object(cart,"prove",side_effect=AssertionError("unexpected central route")):
            self.assert_proved(ball_proof.check(3,X,W),oh.MODE)

    def test_large_exact_antipodes_use_cartesian_before_generic(self):
        X,W=axes(rotated=True)
        self.assertIsNotNone(cart.exact_pairs(X,W))
        self.assertIsNone(oh.exact_orbits(X,W))
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_DEGREE",0), \
             patch.object(ball_proof,"ball_product_proof",return_value=({},dict(proved=False))), \
             patch.object(ball_proof,"ball_generic_proof",side_effect=AssertionError("unexpected generic route")):
            self.assert_proved(ball_proof.check(3,X,W),cart.MODE)

    def test_failed_cartesian_route_preserves_generic_fallback(self):
        X,W=axes(rotated=True)
        generic=ball_proof.ball_generic_proof(3,X,W)
        self.assert_proved(generic,"ball-generic")
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_DEGREE",0), \
             patch.object(ball_proof,"ball_product_proof",return_value=({},dict(proved=False))), \
             patch.object(cart,"prove",return_value=({},dict(proved=False))) as c, \
             patch.object(ball_proof,"ball_generic_proof",return_value=generic) as g:
            self.assertEqual(ball_proof.check(3,X,W),generic)
            c.assert_called_once()
            g.assert_called_once()

    def test_large_equal_failure_reports_actual_fixed_weight_reason(self):
        X=[(Fraction(1,2),Fraction(0),Fraction(0))]
        W=[Fraction(4,1)]
        fixed=({"res_ok": True}, {"proved":False, "reason":"fixed-weight budget"})
        with patch.object(ball_proof,"MAX_GENERIC",0), \
             patch.object(ball_proof,"ball_product_proof",return_value=({},dict(proved=False,reason="not product"))), \
             patch.object(cart,"prove_equal",return_value=fixed):
            self.assertEqual(ball_proof.check(1,X,W),fixed)

    def test_tiny_positive_weight_not_declared_proven_by_dispatch(self):
        X,W=axes(rotated=True)
        W[0]=W[1]=Fraction(1,10**13)
        # Replacing two required weights ruins the exact moment equations,
        # regardless of which strict proof is tried.
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_DEGREE",0), \
             patch.object(ball_proof,"ball_product_proof",return_value=({},dict(proved=False))):
            stored,exist=ball_proof.check(3,X,W)
        self.assertFalse(stored.get("res_ok") and exist.get("proved"))


if __name__=="__main__":
    unittest.main()
