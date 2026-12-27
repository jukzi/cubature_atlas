"""Regression tests of the exact stored sphere residual fallback."""
import math
import os
import sys
import unittest
from fractions import Fraction
from unittest.mock import patch
import numpy as np
from scipy.special import sph_harm_y

sys.path.insert(0,os.path.join(os.path.dirname(os.path.dirname(__file__)),"tools"))
import verify_sphere as s
import verify_rigorous as vr


class SphereStoredTests(unittest.TestCase):
    def setUp(self):
        s.bind(vr)
        self.X = [[Fraction(v) for v in p] for p in ([1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1])]
        self.W = [Fraction(4*math.pi/6)]*6

    def test_exact_axes_and_wrong_degree(self):
        self.assertLess(s.exact_stored_residual(3,self.X,self.W),1e-14)
        self.assertGreater(s.exact_stored_residual(4,self.X,self.W),1e-2)

    def test_perturbation_and_harmonic_bound(self):
        self.X[0][0] += Fraction(1,10**7)
        self.W[1] += Fraction(1,10**6)
        bound = s.exact_stored_residual(5,self.X,self.W)
        X = np.array(self.X,dtype=float)
        W = np.array(self.W,dtype=float)
        X /= np.linalg.norm(X,axis=1)[:,None]
        theta=np.arccos(X[:,2])
        phi=np.arctan2(X[:,1],X[:,0])
        for l in range(1,6):
            for m in range(l+1):
                q = sph_harm_y(l,m,theta,phi)@W / math.sqrt(4*math.pi)
                self.assertGreaterEqual(bound+1e-14,max(abs(q.real),abs(q.imag)))
        self.assertGreater(bound,s.RES_TOL)

    def test_fallback_does_not_change_existence(self):
        with patch.object(s,"prove_sphere",return_value={"proved":True,"weights_proved":"P","pos":True,"res_bound":1e-8}):
            st,ex=s.check(3,self.X,self.W)
        self.assertTrue(st["res_ok"])
        self.assertTrue(ex["proved"])
        self.assertEqual(st["quality_exact"],"PI")
        with patch.object(s,"prove_sphere",return_value={"proved":False,"reason":"rank"}):
            st,ex=s.check(3,self.X,self.W)
        self.assertTrue(st["res_ok"])
        self.assertFalse(ex["proved"])
        self.assertEqual(ex["reason"],"rank")


if __name__=="__main__":
    unittest.main()
