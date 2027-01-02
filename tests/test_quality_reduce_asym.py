"""Unrestricted node-removal regression and actual quality classification."""
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
import quality_reduce_asym as reduce


class QualityReduceTest(unittest.TestCase):
    def test_signed_exterior_is_not_projected(self):
        x=np.array([[2.,2.],[11/3,11/3]])
        w=np.array([2.,-1.])
        problem=reduce.Problem(reduce.Basis('triangle',1),2)
        p=problem.pack(x,w)
        np.testing.assert_array_equal(problem.retract(p),p)
        out,error,_=reduce.fit(problem,p,time.monotonic()+2)
        np.testing.assert_allclose(out,p,atol=1e-14,rtol=0)
        self.assertLess(error,1e-13)
        with tempfile.TemporaryDirectory() as tmp:
            result=reduce.candidate('triangle',1,x,w*.5,{},'test',0,Path(tmp))
        self.assertIsNotNone(result)
        self.assertEqual(result[0]['quality'],'NO')
        self.assertEqual(result[0]['family'],'minimal_pointcount_for_degree_n_NO')

    def test_ambient_spheres_include_radial_equations(self):
        b=reduce.Basis('sphere',2)
        self.assertEqual(b.count,10)
        x=np.array([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]])/math.sqrt(3)
        p=reduce.Problem(b,4)
        z=p.pack(x,np.full(4,.25))
        np.testing.assert_allclose(p.eval(z),0,atol=1e-14)
        outside=p.pack(1.1*x,np.full(4,.25))
        np.testing.assert_array_equal(p.retract(outside),outside)
        self.assertGreater(np.linalg.norm(p.eval(outside)),.01)
        surface=reduce.Basis('sphere',2,surface_only=True)
        self.assertEqual(surface.count,9)
        np.testing.assert_allclose(np.linalg.norm(surface.retract(1.1*x),axis=1),1.)

    def test_single_node_deletion_square(self):
        a=1/math.sqrt(3)
        x=np.array([[a,a],[a,-a],[-a,a],[-a,-a]])
        p=reduce.Problem(reduce.Basis('square',2),3)
        fit,error,steps=reduce.fit(p,p.pack(x[1:],np.full(3,.25)),time.monotonic()+3,20)
        xx,w=p.unpack(fit)
        self.assertLess(error,1e-12)
        self.assertGreater(steps,0)
        self.assertEqual(len(xx),3)
        self.assertLess(reduce.atlas.moment_residual('square',2,xx,4*w),1e-13)
        self.assertEqual(reduce.atlas.quality(float(w.min()),reduce.atlas.margin('square',xx)),'PI')

    def test_refit_only_preserves_sphere_support_count_and_provenance(self):
        x=np.array([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]])/math.sqrt(3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'CA-S2-02-4-PO-MPC.json'
            out=Path(tmp)/'out'
            source=dict(id=path.stem,domain='sphere',family='minimal_pointcount_for_degree_n_PO',
                        dimension=3,degree=2,points=4,quality='PO',origin='found',status='proposed',
                        method='Original candidate method.',reproduce=dict(script='test.py',command='python test.py',seed=42),
                        nodes=(1.000001*x).tolist(),weights=[math.pi]*4)
            reduce.write_rule(path,source)
            self.assertEqual(reduce.main(['--from-rule',str(path),'--degree','2','--seconds','3',
                                         '--surface-only','--refit-only','--out',str(out)]),0)
            rule=reduce.load_rule(out/'CA-S2-02-4-PI-MPC.json')
            self.assertEqual(rule['points'],4)
            self.assertEqual(rule['quality'],'PI')
            self.assertTrue(rule['method'].endswith(source['method']))
            self.assertTrue(rule['reproduce']['command'].startswith('python test.py && '))
            self.assertIn('--refit-only',rule['reproduce']['command'])
            self.assertEqual(rule['reproduce']['seed'][0],42)

    def test_dynamic_workspace_limit(self):
        with patch.object(reduce.interp,'memory_budget',return_value=1):
            with self.assertRaises(reduce.WorkspaceError):
                reduce.workspace_check('cube',3,6)
        with patch.object(reduce.interp,'memory_budget',return_value=10**9):
            self.assertEqual(reduce.workspace_check('cube',3,6),20)


if __name__=='__main__':
    unittest.main()
