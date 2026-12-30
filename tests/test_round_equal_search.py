"""Fixed-density shell and torus solver regressions."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT/"code")]
import build_atlas as atlas
import round_equal_search as solver


class RoundEqualTest(unittest.TestCase):
    def test_torus_analytic_fourier_jacobian(self):
        n = 5
        p = np.random.default_rng(42).uniform(0,6,(8,2))
        blocks = solver.torus_basis(n)
        J = solver.torus_eval(n,p,blocks,True)
        h = 1e-6
        for j in range(p.size):
            d = np.zeros_like(p)
            d.flat[j] = h
            diff = (solver.torus_eval(n,p+d,blocks)-solver.torus_eval(n,p-d,blocks))/(2*h)
            np.testing.assert_allclose(J[:,j],diff,atol=2e-8,rtol=2e-7)

    def test_torus_high_degree_meridian_basis(self):
        # The old power basis lost numerical rank at degree 17.
        # The same independent polynomial space must be retained, and
        # its Fourier representation must be orthonormal in surface area.
        for n in (17, 25, 31):
            blocks = solver.torus_basis(n)
            v = np.arange(8*n+16)*2*np.pi/(8*n+16)
            weight = (2+np.cos(v))/(2*len(v))
            theta = v[:,None]*np.arange(n+1)
            total = 0
            for m,C,S,rhs in blocks:
                count = 2*((n-m-m%2)//2)+1
                self.assertEqual(len(rhs),count)
                total += count*(1 if m == 0 else 2)
                values = np.cos(theta)@C + np.sin(theta)@S
                np.testing.assert_allclose(values.T@(weight[:,None]*values),
                                           np.eye(count),atol=5e-12,rtol=0)
                if m == 0:
                    np.testing.assert_allclose(values.T@weight,rhs,atol=1e-12,rtol=0)
            expected = sum(1 for a in solver.interp.indices(n,3)
                           if sum(a)%2 == 0 and a[2] < 4)
            self.assertEqual(total,expected)

    def test_torus_polishing_checks_all_monomials(self):
        # Four representatives of a degree-three antipodal rule; a
        # deliberately perturbed angle spoils its exactness.
        X=np.array([[-2.6260505483737324,-.9956388137167308,.58855343539484],
                    [.5049872307023987,-1.3091575362681704,.8023728865590798],
                    [1.3232989167281084,-2.666763279923993,-.2130719304111881],
                    [1.4483529926091063,1.0877423898616925,.9820402013515699]])
        p=np.c_[np.arctan2(X[:,1],X[:,0]),np.arctan2(X[:,2],np.hypot(X[:,0],X[:,1])-2)]
        p[0,0]+=1e-5
        raw,_=solver.coordinates("torus",p)
        weights=np.full(8,atlas.VOL["torus"]/8)
        self.assertGreater(atlas.moment_residual("torus",3,np.vstack([raw,-raw]),weights),1e-8)
        polished=solver.polish_torus(3,p)
        self.assertLess(atlas.moment_residual("torus",3,polished,weights),1e-12)
        np.testing.assert_array_equal(polished[:4],-polished[4:])

    def test_first_degree_fixed_weights(self):
        for domain in ("shell","torus"):
            X,W = solver.search(domain,1,tries=1,seconds=1)
            self.assertEqual(len(X),2)
            self.assertEqual(W.max(),W.min())
            if domain=="torus":
                self.assertLess(atlas.theoretical_weight_deviation(domain,X,W),atlas.THEO_WEIGHT_TOL)
            self.assertLess(atlas.moment_residual(domain,1,X,W),atlas.RES_TOL)


if __name__=="__main__":
    unittest.main()
