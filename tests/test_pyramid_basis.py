"""Independent exact binomial checks for the pyramid Jacobi fallback."""
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import verify_rigorous as vr


def homogeneous(alpha, n, a, s):
    """Independent exact binomial expansion of homogeneous Jacobi and partials."""
    v = da = ds = Fraction(0)
    for m in range(n+1):
        p, q = n-m, m
        c = Fraction(comb(n+alpha, m)*comb(n, n-m), 2**n)
        am, ap = a-s, a+s
        v += c*am**p*ap**q
        left = c*p*am**(p-1)*ap**q if p else 0
        right = c*q*am**p*ap**(q-1) if q else 0
        da += left+right
        ds += right-left
    return v, da, ds


def exact_basis(a, xyz):
    i,j,k = a
    x,y,z = xyz
    p,pa,ps = homogeneous(0,i,x,1-z)
    q,qa,qs = homogeneous(0,j,y,1-z)
    r,ra,_ = homogeneous(2*i+2*j+2,k,2*z-1,Fraction(1))
    return p*q*r, pa*q*r, p*qa*r, 2*p*q*ra-ps*q*r-p*qs*r


class PyramidBasis(unittest.TestCase):
    def tearDown(self):
        vr._pyramid_factor_centre.cache_clear()

    def test_exact_value_gradient_boxes(self):
        idx = [(0,0,0),(2,0,4),(1,3,2),(4,2,1),(0,0,12),(2,4,8),(8,4,4),(0,2,18),(6,6,8)]
        par = SimpleNamespace(dom='pyramid', mode='sym', idx=idx, pyramid_basis=True)
        # Includes an apex, exterior point and nonzero horizontal coordinates.
        c0 = np.array([[.25,-.375,.5],[0.,0.,1.],[-.125,.25,-.25]])
        for h in (0., 2.**-42, 2.**-22, 2.**-10):
            value, grad = vr.basis_enclosure_block(par,20,c0,np.full(c0.shape,h),True)
            for col in range(len(c0)):
                for sign in [(-1,-1,-1),(1,1,1),(1,-1,1),(-1,1,-1),(0,0,0)]:
                    xyz = [Fraction(float(t))+sigma*Fraction(h) for t,sigma in zip(c0[col],sign)]
                    for row,a in enumerate(idx):
                        for exact,(lo,hi) in zip(exact_basis(a,xyz),[value]+grad):
                            self.assertLessEqual(Fraction(float(lo[row,col])),exact)
                            self.assertLessEqual(exact,Fraction(float(hi[row,col])))

    def test_fallback_only_after_original_failure(self):
        # A tracked small positive rule; force a failed stock proof solely in
        # the test to exercise the exact real fallback without new rule files.
        paths = sorted(ROOT.glob('rules/*/pyramid/CA-P3-01-1-PI-*.json'))
        if not paths:
            self.skipTest('No degree-one pyramid rule in this test checkout')
        rule = str(paths[0])
        original = vr.check_rule(rule)
        self.assertEqual(vr.verdict(original),(True,True))
        self.assertNotIn('basis',original['exist'])
        prove = vr.prove
        def fail_stock(*args, **kwargs):
            if not kwargs.get('pyramid_basis'):
                return {'proved':False,'reason':'simulated original failure'}
            return prove(*args,**kwargs)
        with patch.object(vr,'prove',side_effect=fail_stock) as mocked:
            alternative=vr.check_rule(rule)
        self.assertEqual(vr.verdict(alternative),(True,True))
        self.assertEqual(alternative['stored'],original['stored'])
        self.assertEqual(alternative['exist']['basis'],'pyramid-jacobi')
        self.assertEqual(mocked.call_count,2)
        self.assertFalse(mocked.call_args_list[0].kwargs.get('pyramid_basis',False))
        self.assertTrue(mocked.call_args_list[1].kwargs['pyramid_basis'])


if __name__ == '__main__':
    unittest.main()
