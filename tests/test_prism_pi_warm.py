"""Bounded regression of independent prism warm refitting."""
from pathlib import Path
import sys
import tempfile
import unittest
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import prism_pi_warm as p
from rule_io import load_rule

class PrismPIWarmTests(unittest.TestCase):
    def test_exact_basis_and_jacobian(self):
        rows=np.array([[.2,.3,.4,.6],[.4,.2,0.,.4]])
        pairs=np.array([True,False]);s=p.System(5,True)
        B=p.C.Basis('prism',5,check_ortho=False)
        np.testing.assert_allclose(s.phi(rows[:,:3]),B(rows[:,:3])[:,s.keep],rtol=1e-13,atol=1e-14)
        J,active=s.jacobian(rows,pairs);step=np.arange(1,active.sum()+1)*1e-7
        d=np.zeros_like(rows);d[active]=step
        np.testing.assert_allclose((s.residual(rows+d)-s.residual(rows-d))/2,J@step,rtol=1e-7,atol=1e-13)

    def test_warm_symmetry_and_real_homotopy_reduction(self):
        source=next((ROOT/'rules/minimal_fully_symmetric/prism').glob('CA-W3-05-*.json'))
        r=load_rule(source);rows,pairs,mirror=p.representatives(r['nodes'],r['weights'])
        self.assertTrue(mirror);self.assertEqual(len(p.expand(rows,pairs)[1]),r['points'])
        self.assertTrue(p.valid(5,rows,pairs,mirror))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(p.main(['--from-rule',str(source),'--degree','3','--target','8','--tries','3','--seconds','3','--out',tmp]),0)
            result=[load_rule(x) for x in Path(tmp).glob('CA-*.json')]
            self.assertTrue(result)
            best=min(result,key=lambda r:r['points'])
            self.assertLess(best['points'],r['points'])
            self.assertLess(p.atlas.moment_residual('prism',3,np.asarray(best['nodes']),np.asarray(best['weights'])),3e-14)
