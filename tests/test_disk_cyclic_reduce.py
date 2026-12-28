import os
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.special import eval_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'code'),str(ROOT/'tools')]
import disk_cyclic_reduce as d


class CyclicDisk(unittest.TestCase):
    def test_all_even_zernike_and_analytic_derivatives(self):
        rows=np.array([(l,m,s) for l in range(0,9,2) for m in range(0,l+1,2)
                       for s in range(1+(m!=0))],dtype=np.int64)
        u=np.array([.22,.58,.91,.3,-1.2,2.4,.15,.4,.45])
        y,J=d.moments(rows,u)
        r,t,w=u.reshape(3,-1)
        expected=[]
        for l,m,s in rows:
            h=r**m*eval_jacobi((l-m)//2,0,m,2*r*r-1)
            a=np.sin(m*t) if s else np.cos(m*t)
            expected.append(np.sqrt((l+1)*(1+(m>0)))*np.sum(h*a*w)-(l==0))
        np.testing.assert_allclose(y,expected,rtol=0,atol=3e-14)
        h=2e-7
        numeric=np.column_stack([(d.moments(rows,u+h*e)[0]-d.moments(rows,u-h*e)[0])/(2*h)
                                 for e in np.eye(len(u))])
        np.testing.assert_allclose(J,numeric,rtol=3e-7,atol=2e-8)
        if os.environ.get('CUBATURE_TEST_REQUIRE_NUMBA')=='1':
            self.assertTrue(d.moments_fast.signatures)

    def test_optional_positive_center_mass(self):
        rows=np.array([(l,m,s) for l in range(0,9,2) for m in range(0,l+1,2)
                       for s in range(1+(m!=0))],dtype=np.int64)
        u=np.array([.22,.58,.91,.3,-1.2,2.4,.15,.3,.45,.1])
        y,J=d.moments(rows,u)
        expected=np.array([np.sqrt(l+1)*(-1)**(l//2) if m==0 else 0
                           for l,m,s in rows])
        np.testing.assert_allclose(y-d.moments(rows,u[:-1])[0],u[-1]*expected,atol=2e-15)
        np.testing.assert_allclose(J[:,-1],expected,atol=2e-15)
        h=2e-7
        numeric=np.column_stack([(d.moments(rows,u+h*e)[0]-d.moments(rows,u-h*e)[0])/(2*h)
                                 for e in np.eye(len(u))])
        np.testing.assert_allclose(J,numeric,rtol=3e-7,atol=2e-8)

    def test_cli_can_replace_a_pair_with_the_center(self):
        from rule_io import load_rule
        source=ROOT/'rules/minimal_pointcount_for_degree_n_PI/disk/CA-B2-05-7-PI-MPC.json'
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable,str(ROOT/'code/disk_cyclic_reduce.py'),
                            '--source',str(source),'--degree','3','--target','5',
                            '--seed','515','--seconds','15','--out',out],
                           cwd=ROOT,check=True,capture_output=True,timeout=25)
            rule=load_rule(Path(out)/'CA-B2-03-5-PI-MPC.json')
            self.assertEqual(len(rule['nodes']),5)
            self.assertEqual(rule['nodes'][-1],[0.,0.])
            self.assertGreater(min(rule['weights']),0)
            self.assertLess(d.atlas.moment_residual('disk',3,np.array(rule['nodes']),
                                                   np.array(rule['weights'])),d.atlas.RES_TOL)

    def test_pairs_preserve_mass_and_reject_mismatch(self):
        x=[[.2,.3],[-.2,-.3],[0,0],[.5,-.4],[-.5,.4]]
        w=[.4,.4,.3,1.,1.]
        r,t,m=d.pairs(dict(nodes=x,weights=w))
        self.assertEqual(len(r),2)
        np.testing.assert_allclose(m,np.array([.8,2.])/np.pi,rtol=0,atol=1e-15)
        with self.assertRaises(ValueError):
            d.pairs(dict(nodes=x,weights=[.4,.5,.3,1,1]))
