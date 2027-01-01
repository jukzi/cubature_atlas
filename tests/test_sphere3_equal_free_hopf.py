"""Small exact examples and algebra checks for the unrestricted S³ route."""
import math
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

import numpy as np
from flint import ctx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sphere3_equal_free_hopf import Basis, components, float_jac, prove_equal_hopf
from verify_embedding import ball, stereo_eval


class Sphere3EqualFreeHopfTests(unittest.TestCase):
    def setUp(self):
        # Union of two congruent, separately exact degree-3 crosspolytopes;
        # the rational Householder reflection makes every node distinct.
        v=[1,2,3,4]
        I=[[F(int(i==j)) for j in range(4)] for i in range(4)]
        H=[[I[i][j]-F(2*v[i]*v[j],sum(x*x for x in v))
            for j in range(4)] for i in range(4)]
        self.X=[tuple(sign*x for x in row) for row in I+H for sign in (-1,1)]
        self.W=[F(1,len(self.X))]*len(self.X)

    def test_complete_mode_dimensions(self):
        for p in (1,2,3,6,16):
            self.assertEqual(len(components(p)),sum((j+1)**2 for j in range(p+1))-1)

    def test_arb_derivative_agrees_with_float_proposal(self):
        rows=components(4)
        chart=(2,1,[0,1,3])
        t=[F(1,7),F(2,7),F(-1,11)]
        with ctx.workprec(128):
            x,D=stereo_eval(chart,list(map(ball,t)))
            basis=Basis(rows)
            actual=np.asarray([[float(v) for v in G] for G in basis.grad(x,D,[0,1,2])])
            x=np.asarray([[float(v) for v in x]])
            D=np.asarray([[[float(v) for v in row] for row in D]])
            J=float_jac(x,D,rows)
            np.testing.assert_allclose(actual,J,rtol=1e-11,atol=1e-12)

    def test_fixed_equal_degree_two(self):
        proof=prove_equal_hopf(2,self.X,self.W)
        self.assertTrue(proof.get("proved"),proof)
        self.assertEqual(proof["equations"],13)
        self.assertEqual(proof["exact_normalized_weight"],"1/16")
        self.assertLess(proof["dist"],1e-12)

    def test_reject_unequal_weights_and_duplicate_nodes(self):
        W=list(self.W)
        W[0]+=F(1,1000)
        self.assertFalse(prove_equal_hopf(2,self.X,W).get("proved"))
        X=list(self.X)
        X[-1]=X[0]
        self.assertFalse(prove_equal_hopf(2,X,self.W).get("proved"))


if __name__=="__main__":
    unittest.main()
