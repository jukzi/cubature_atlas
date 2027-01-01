"""Small analytic basis and balanced deletion regression."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
from prism_equal_thin import System, encode, decode, keep_indices, separation_terms
from embedded_prism_basis import prism_basis


class PrismEqualThinTest(unittest.TestCase):
    def test_basis_and_collapsed_derivatives(self):
        X=np.array([[.2,.3,.4],[.65,.21,-.5],[.001,.998,.9]])
        p=encode(X)
        system=System(8)
        f,j=system.eval(p,True)
        values,grad=prism_basis(X,8)
        order=[(i,d-i,k) for d in range(9) for k in range(9-d) for i in range(d+1)]
        rows=[order.index(tuple(row)) for row in system.rows]
        g=grad[rows].transpose(1,0,2)
        u,v,w=((1-np.cos(p))/2).T
        sine=np.sin(p)
        np.testing.assert_allclose(decode(p),X,atol=2e-15)
        np.testing.assert_allclose(f,values[rows].T,atol=2e-12)
        np.testing.assert_allclose(j[0::3],g[:,:,0]*(.5*(1-v)*sine[:,0])[:,None],atol=2e-11)
        np.testing.assert_allclose(j[1::3],(g[:,:,1]-u[:,None]*g[:,:,0])*(.5*sine[:,1])[:,None],atol=2e-11)
        np.testing.assert_allclose(j[2::3],g[:,:,2]*sine[:,2,None],atol=2e-11)

    def test_driver_selects_proved_higher_degree_source(self):
        import family_search as driver
        source=driver.Entry(Path('degree17.json'),17,1552,'PI')
        smaller=driver.Entry(Path('degree15.json'),15,925,'PI')
        job=driver.Search.__new__(driver.Search)
        job.dom='prism'
        job.n=16
        job.folder=Path('equal_weights')
        job.lower=300
        job.start=1201
        job.upper=1551
        job.best=None
        job.timed_out=False
        job.args=SimpleNamespace(seed=42,timeout=180,tries=3)
        def run(*args):
            job.best=Path('candidate.json')
        with patch.object(driver,'catalog',return_value=[smaller,source]), \
             patch('prepare_pr_rules.is_proven_and_ready',return_value=True), \
             patch.object(job,'run',side_effect=run) as invoke:
            job.facet_equal_search()
        args=invoke.call_args.args
        self.assertEqual(args[0],'prism_equal_thin.py')
        self.assertEqual(args[args.index('--source')+1],source.path.resolve())
        self.assertEqual(args[args.index('--target')+1],1201)

    def test_spacing_hinge_derivative(self):
        p=encode(np.array([[.2,.3,.4],[.201,.299,.4],[.5,.1,-.3]]))
        r,J=separation_terms(p,.01,True)
        self.assertEqual(len(r),1)
        for k in range(p.size):
            plus=p.copy()
            minus=p.copy()
            plus.ravel()[k]+=1e-6
            minus.ravel()[k]-=1e-6
            num=(separation_terms(plus,.01,False)[0]-separation_terms(minus,.01,False)[0])/2e-6
            np.testing.assert_allclose(J[k],num,atol=2e-8)

    def test_balanced_delete_retains_requested_count(self):
        F=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        keep=keep_indices(F,2,np.random.default_rng(42))
        self.assertEqual(int(keep.sum()),2)
        np.testing.assert_allclose(F[keep].sum(0),0)


if __name__=='__main__':
    unittest.main()
