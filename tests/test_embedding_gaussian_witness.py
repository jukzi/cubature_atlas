"""Exact shared-node certificates for weighted Gaussian cubature."""
import math
from fractions import Fraction as F
import sys
import unittest
from pathlib import Path
from flint import arb,ctx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import verify_embedding as emb
from embedding_gaussian_witness import witness,reconstruct,rational_moment


class GaussianEmbeddedProofTests(unittest.TestCase):
    def test_gaussian_target_and_absolute_scale(self):
        with ctx.workprec(128):
            self.assertTrue(emb.target('space_gauss',(2,4,0)).contains(
                arb(3)/8*arb.pi()*arb.pi().sqrt()))
            self.assertEqual(emb.target('space_gauss',(1,2,0)),arb(0))
            self.assertTrue(emb.gaussian_abs((1,2,0)).contains(arb.pi()/2))

    def test_exact_common_two_triangles_witness(self):
        a,b,c = math.sqrt(2),math.sqrt(.5),math.sqrt(1.5)
        A = [(0,a,0,0),(-c,-b,0,0),(c,-b,0,0)]
        B = [(0,0,0,-a),(0,0,c,b),(0,0,-c,b)]
        floats = [(0,0,0,0)]+A+B+[tuple(-u-v for u,v in zip(x,y)) for x in A for y in B]
        X = [tuple(F(str(v)) for v in x) for x in floats]
        def norm(v):
            return F(str(v*math.pi**2))
        W = [norm(.25)]+[norm(1/12)]*6+[norm(1/36)]*9
        ix = list(range(1,7))
        w = [norm(1/6)]*6
        with ctx.workprec(128):
            cert = witness('vanzandt_gaussian_2019','hyperspace_gauss',4,X,W,ix,w,'PI','PI')
            self.assertEqual(cert['mode'],'joint-gaussian-algebraic-witness')
            self.assertLess(cert['dist'],1e-12)
            self.assertIsNone(witness('unrelated','hyperspace_gauss',4,X,W,ix,w,'PI','PI'))
            bad = list(w);bad[0] += F(1,10**5)
            self.assertIsNone(witness('vanzandt_gaussian_2019','hyperspace_gauss',4,X,W,ix,bad,'PI','PI'))
            X[1] = (F(0),F(2),F(0),F(0))
            self.assertIsNone(witness('vanzandt_gaussian_2019','hyperspace_gauss',4,X,W,ix,w,'PI','PI'))

    def test_rotated_simplex_radicals(self):
        x = F(str((math.sqrt(3)+math.sqrt(15))/6))
        self.assertEqual(reconstruct(x),{3:F(1,6),15:F(1,6)})
        self.assertEqual(rational_moment((2,4,0,0)),{1:F(3,8)})
        self.assertEqual(rational_moment((1,0,0,0)),{})


if __name__=='__main__':
    unittest.main()
