"""Small invariant and geometry regressions for symmetric triangle TW search."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
from triangle_theoretical_orbits import nodes,system,expand
from triangle_theoretical_polish import exact_mean,polish,parameters
from family_search import symmetric_fixed_solver_available

class TriangleTheoreticalOrbitsTests(unittest.TestCase):
    def test_invariant_residual_complex_step(self):
        p=np.array([.18,.85,.61,.41])
        f,k=system(5)
        self.assertEqual(k,4)
        self.assertEqual(nodes(p,2,1,1).shape,(4,3))
        q=p.astype(complex)
        q[0]+=1e-25j
        derivative=f(q,2,1,1).imag/1e-25
        v=np.zeros(len(p))
        v[0]=1e-6
        np.testing.assert_allclose(derivative,(f(p+v,2,1,1)-f(p-v,2,1,1))/2e-6,rtol=2e-7,atol=2e-8)

    def test_projected_dubiner_high_degree(self):
        for degree,k in ((16,29),(20,43)):
            self.assertTrue(symmetric_fixed_solver_available(
                "symmetric_theoretical_weights","triangle",degree))
            residual,n=system(degree)
            self.assertEqual(n,k)
            p=np.array([.18,.85,.61,.41,.09,.75])
            direction=np.arange(1,len(p)+1)/len(p)
            analytic=residual.jac(p,2,2,1)@direction
            numerical=(residual(p+1e-6*direction,2,2,1)
                       -residual(p-1e-6*direction,2,2,1))/2e-6
            np.testing.assert_allclose(analytic,numerical,rtol=1e-6,atol=2e-7)

    def test_exact_target_polish(self):
        self.assertEqual(str(exact_mean(1,0)), "3/4")
        self.assertEqual(str(exact_mean(0,1)), "9/20")
        # A known q4 full S3 solution, deliberately shifted in one coordinate.
        f,_=system(4)
        fit=least_squares(f,np.array([.16,.5,.9]),jac="cs",args=(3,0,0),bounds=(1e-5,1-1e-5))
        u=fit.x+np.array([1e-7,0,0])
        corrected=polish(4,u,3,0,0)
        self.assertLess(float(np.max(abs(f(corrected,3,0,0)))),1e-12)
        X,W=expand(corrected,3,0,0)
        q,m,g,c=parameters(X)
        self.assertEqual((m,g,c),(3,0,0))
        self.assertLess(float(np.max(abs(f(q,m,g,c)))),1e-12)

    def test_full_orbit_exact_weight_fit(self):
        f,_=system(4)
        opt=least_squares(f,np.array([.16,.5,.9]),jac="cs",args=(3,0,0),bounds=(1e-5,1-1e-5),gtol=1e-13,ftol=1e-13,xtol=1e-13)
        self.assertLess(np.max(np.abs(f(opt.x,3,0,0))),1e-10)
        X,W=expand(opt.x,3,0,0)
        self.assertEqual(len(X),9)
        self.assertAlmostEqual(W.sum(),.5)
        self.assertTrue(np.all(W>0))
        for i in range(5):
            for j in range(5-i):
                import math
                self.assertAlmostEqual(W@(X[:,0]**i*X[:,1]**j),math.factorial(i)*math.factorial(j)/math.factorial(i+j+2),places=11)

if __name__=="__main__":unittest.main()
