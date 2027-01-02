"""Small exact fixed-weight cyclic witness regressions."""
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from hyperball_cyclic_proof import basis, distinct, prove
import verify_4d


def shell(rho, phase=0):
    # For p=2, C5/f2 kills every nonradial character.
    r=math.sqrt((1-rho*rho)/2)
    return [[F(str(r*math.cos(2*math.pi*j/5+phase))),
             F(str(r*math.sin(2*math.pi*j/5+phase))),
             F(str(r*math.cos(4*math.pi*j/5))),
             F(str(r*math.sin(4*math.pi*j/5)))] for j in range(5)]


class CyclicProof(unittest.TestCase):
    def test_complete_real_basis(self):
        for p,m,f in [(2,5,2),(4,7,3),(20,25,9)]:
            # One independent real dimension per character-zero complex
            # monomial: self-conjugates real; conjugate pair real+imag.
            raw=sum(1 for e in itertools.product(range(p+1),repeat=4)
                    if 0<sum(e)<=p and (e[0]-e[1]+f*(e[2]-e[3]))%m==0)
            self.assertEqual(len(basis(p,m,f)),raw)
        self.assertEqual(len(basis(20,25,9)),425)

    def test_fixed_equal(self):
        X=shell(math.sqrt(1/3))
        W=[F(1,5)]*5
        result=prove(2,X,W)
        self.assertTrue(result and result["equal_weights_proved"])
        self.assertLess(result["dist_exact"],F(1,10**12))
        self.assertLess(result["contraction"],1)

    def test_fixed_theoretical(self):
        # rho1=1/3, rho2=2/3; weighted radial mean is
        # 1-(rho1^3+rho2^3)/(rho1+rho2)=2/3, exactly.
        X=shell(F(1,3))+shell(F(2,3),.2)
        W=[F(1,15)]*5+[F(2,15)]*5
        result=prove(2,X,W)
        self.assertTrue(result and result["theoretical_weights_proved"])
        self.assertLess(result["dist_exact"],F(1,10**12))
        self.assertLess(result["contraction"],1)

    def test_reject_incomplete_orbits(self):
        X=shell(math.sqrt(1/3))
        X[2][0]+=F(1,10000)
        self.assertIsNone(prove(2,X,[F(1,5)]*5))

    def test_reject_wrong_weights(self):
        X=shell(math.sqrt(1/3))
        W=[F(1,5)]*5
        W[2]+=F(1,10000)
        self.assertIsNone(prove(2,X,W))

    def test_memory_guard(self):
        X=shell(math.sqrt(1/3))
        with patch("hyperball_cyclic_proof.workspace_budget_bytes", return_value=0):
            self.assertIsNone(prove(2,X,[F(1,5)]*5))

    def test_exact_disjoint_boxes(self):
        X=[[F(0)]*4,[F(1,10000),F(0),F(0),F(0)]]
        self.assertTrue(distinct(X,F(1,100000)))
        self.assertFalse(distinct(X,F(1,10000)))

    def test_guard_does_not_replace_stock_check(self):
        X=[[F(0)]*4]
        W=[F(1)]
        with patch("hyperball_cyclic_proof.prove") as cyclic:
            stored,exist=verify_4d.check("hyperball",12,X,W)
        self.assertFalse(stored["res_ok"])
        self.assertFalse(exist["proved"])
        cyclic.assert_not_called()


if __name__=="__main__":
    unittest.main()
