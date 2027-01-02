import math
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import verify_4d as V
import pentatope_symmetric_proof as P


class SymmetricPentatopeProof(unittest.TestCase):
    @staticmethod
    def rule():
        # Degree-two, five-node exact symmetric formula.
        a=(1+math.sqrt(8/3))/5
        b=(1-a)/4
        x=[tuple(Fraction(str(a if i==j else b)) for j in range(4)) for i in range(5)]
        w=[Fraction(1,120)]*5
        return x,w

    def test_complete_basis(self):
        for n in range(9):
            elementary=sum(1 for a in range(n//2+1) for b in range(n//3+1)
                           for c in range(n//4+1) for d in range(n//5+1) if 2*a+3*b+4*c+5*d<=n)
            self.assertEqual(elementary,len(list(P.partitions(n))))

    def test_small_proof_and_actual_stored_residual(self):
        x,w=self.rule()
        o,_=V.detect_orbits('pentatope',np.array(x,float),np.array(w,float),x)
        bound,ex=P.prove(2,x,w,o)
        exact=V.stored_residual('pentatope',2,x,w)
        self.assertGreaterEqual(Fraction(bound),exact)
        self.assertLess(bound,1e-11)
        self.assertTrue(ex['proved'])
        self.assertTrue(ex['pos'])
        self.assertEqual(ex['equations'],2)
        stock=V.prove('pentatope',2,np.array(x,float),np.array(w,float),x,w)
        self.assertTrue(stock['proved'])

    def test_bad_stored_residual(self):
        x,w=self.rule()
        w=[v+Fraction(1,10**7) for v in w]
        o,_=V.detect_orbits('pentatope',np.array(x,float),np.array(w,float),x)
        self.assertIsNone(P.prove(2,x,w,o))

    def test_missing_orbit_member(self):
        x,w=self.rule()
        o,_=V.detect_orbits('pentatope',np.array(x[:-1],float),np.array(w[:-1],float),x[:-1])
        self.assertIsNone(o)
        self.assertIsNone(P.prove(2,x[:-1],w[:-1],o))

    def test_nonpositive_or_exterior(self):
        x,w=self.rule()
        o,_=V.detect_orbits('pentatope',np.array(x,float),np.array(w,float),x)
        self.assertIsNone(P.prove(2,x,[-v for v in w],o))
        y=[(-x[0][0],*x[0][1:]),*x[1:]]
        self.assertIsNone(P.prove(2,y,w,o))

    def test_distinctness_and_dynamic_budget(self):
        x,w=self.rule()
        self.assertFalse(P._separated([x[0],x[0]],1e-15))
        o,_=V.detect_orbits('pentatope',np.array(x,float),np.array(w,float),x)
        with patch('add_interpolation.memory_budget',return_value=1):
            self.assertIsNone(P.prove(2,x,w,o))


if __name__=='__main__':
    unittest.main()
