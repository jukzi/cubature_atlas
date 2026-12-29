"""Fast regressions for the adaptive 4D invariant warm route."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"),str(ROOT/"tools")]
import four_d_warm_search as warm
import search_memory
import family_search as search


class Warm4DTests(unittest.TestCase):
    def test_invariant_dimensions_beyond_old_caps_and_ram_guard(self):
        for dom,n,expected in (("tesseract",19,71),("pentatope",17,119)):
            self.assertEqual(len(warm.invariant_exponents(dom,n)),expected)
            self.assertEqual(warm.equation_count(dom,n),expected)
            with patch.object(search_memory,"available_ram_bytes",return_value=16*2**30):
                self.assertIsNone(warm.budget_reason(dom,n,2400))
            with patch.object(search_memory,"available_ram_bytes",return_value=1024):
                self.assertIn("RAM workspace allowance",warm.budget_reason(dom,n,2400))

    def test_normalized_moments_and_analytic_derivatives(self):
        for dom in ("tesseract","pentatope"):
            exps=warm.invariant_exponents(dom,5)
            if dom=="tesseract":
                cfg=[next(item for item in warm.templates() if item[2]==(0,1,1,2)),
                     next(item for item in warm.templates() if item[2]==(1,1,1,1))]
                x=np.array([.6,.31,.74,.4,.55])
                problem=warm.BoxProblem(5,cfg,exps)
            else:
                cfg=[1,4,6]
                rng=np.random.default_rng(42)
                x=np.concatenate([warm.random_block(dom,item,rng) for item in cfg])
                problem=warm.SimplexProblem(5,cfg,exps)
            residual,J=problem.evaluate(x)
            for i in range(len(x)):
                h=1e-6
                plus=x.copy()
                minus=x.copy()
                plus[i]+=h
                minus[i]-=h
                fd=(problem.evaluate(plus)[0]-problem.evaluate(minus)[0])/(2*h)
                np.testing.assert_allclose(fd,J[:,i],rtol=2e-6,atol=2e-7)
            X,W=problem.expand(x)
            if dom=="pentatope":
                lam=np.column_stack([X,1-X.sum(axis=1)])
                scale=problem.scale
                actual=np.array([24*scale[j]*np.sum(W*np.prod(lam**np.array(a),axis=1))-1
                                 for j,a in enumerate(exps)])
                np.testing.assert_allclose(actual,residual,rtol=1e-12,atol=1e-12)

    def test_seed_orbits_and_cap_after_reduction(self):
        import itertools
        nodes=list(itertools.product((-1/np.sqrt(3),1/np.sqrt(3)),repeat=4))
        rule=dict(domain="tesseract",nodes=nodes,weights=[1.]*16)
        cfg,blocks=warm.source_orbits(rule)
        self.assertEqual(sum(warm.orbit_size("tesseract",q) for q in cfg),16)
        fitted=warm.layout("tesseract",cfg,blocks,4,80,np.random.default_rng(3),0)
        self.assertIsNotNone(fitted)
        items,x,count=fitted
        self.assertLessEqual(count,80)
        self.assertEqual(len(x),sum(warm.orbit_dof("tesseract",q) for q in items))
        self.assertAlmostEqual(sum(x[np.cumsum([0]+[warm.orbit_dof("tesseract",q) for q in items])[:-1]]),1)
        # Reusing a layout containing an origin must not compare numpy
        # arrays for equality when considering another singleton orbit.
        center=next(item for item in warm.templates() if item[0]==1)
        with_center=warm.layout("tesseract",[center]+cfg,[np.array([.01])]+blocks,
                                 8,80,np.random.default_rng(4),1)
        if with_center is not None:
            self.assertEqual(sum(q[0]==1 for q in with_center[0]),1)

    def test_dispatch_does_not_skip_above_legacy_caps(self):
        for dom,n in (("tesseract",19),("pentatope",17)):
            calls=[]
            job=SimpleNamespace(family="minimal_fully_symmetric",dom=dom,n=n,upper=2000,
                                count=None,lower=10,compatible_symmetric_incumbent=lambda **kw:None,
                                four_dimensional_warm=lambda cap:calls.append(cap))
            search.Search.four_dimensional(job)
            self.assertEqual(calls,[2000])


if __name__=="__main__":
    unittest.main()
