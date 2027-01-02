"""Warm two-rule physical unions, including full symmetry strata."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"code")]
import embedded_search as es
import embedded_union_warm as warm
from symmetric_embedding import is_symmetric_embedded


class EmbeddedUnionWarmTests(unittest.TestCase):
    def test_exact_overlap_keeps_both_masses(self):
        up={"nodes":[[0.,0.],[.3,.1],[.5,.4]],"weights":[.1,.2,.3]}
        lo={"nodes":[[0.,0.],[.31,.1]],"weights":[.4,.5]}
        result=warm.exact_union(up,lo)
        x,wh,wl,s=es.pair_parts(result)
        self.assertEqual((len(wh),len(wl),len(x),s),(3,2,4,1))
        np.testing.assert_array_equal(x[0],[0.,0.])
        self.assertEqual((wh[0],wl[0]),(.1,.4))
        merged=next(warm.merge_starts(result))
        x,wh,wl,s=es.pair_parts(merged)
        self.assertEqual((len(wh),len(wl),len(x),s),(3,2,3,2))
        np.testing.assert_allclose(x[1],[.305,.1])
        np.testing.assert_allclose(wh.sum(),.6)
        np.testing.assert_allclose(wl.sum(),.9)

    def test_no_false_duplicate(self):
        up={"nodes":[[0.,0.],[.3,.1],[.5,.4]],"weights":[.1,.2,.3]}
        lo={"nodes":[[2e-10,0.],[.31,.1]],"weights":[.4,.5]}
        result=warm.exact_union(up,lo)
        self.assertEqual(es.pair_parts(result)[3],0)
        self.assertEqual(es.pair_cost(result),(5,2))

    def test_actual_symmetric_sphere_pair(self):
        from itertools import product
        axes=np.vstack((np.eye(3),-np.eye(3)))
        corners=np.asarray(list(product((-1.,1.),repeat=3)))/math.sqrt(3)
        v=4*math.pi
        up=dict(id="source-high",domain="sphere",degree=5,points=14,quality="PI",
                nodes=np.vstack((axes,corners)).tolist(),weights=[v/15]*6+[v*3/40]*8)
        lo=dict(id="source-low",domain="sphere",degree=3,points=6,quality="PI",
                nodes=axes.tolist(),weights=[v/6]*6)
        result=warm.fit_sources(up,lo,5,3.,cap=14,symmetric=True,trial_seconds=1.,target=14)
        self.assertIsNotNone(result)
        self.assertEqual(es.pair_cost(result),(14,6))
        self.assertTrue(es.valid_pair("sphere",5,*result))
        self.assertTrue(is_symmetric_embedded(es.candidate_record("sphere",5,result,None,"test",42)))

    def test_no_quality_relaxation_or_unmodified_union(self):
        up=dict(id="high",domain="triangle",degree=5,points=7,quality="NO")
        lo=dict(id="low",domain="triangle",degree=3,points=4,quality="PI")
        self.assertIsNone(warm.fit_sources(up,lo,5,1.))
        # A disjoint union cannot be returned before a valid two-system fit.
        up={"id":"high","domain":"triangle","degree":5,"points":3,"quality":"PI",
            "nodes":[[.1,.1],[.2,.1],[.3,.1]],"weights":[.1,.2,.2]}
        lo={"id":"low","domain":"triangle","degree":3,"points":2,"quality":"PI",
            "nodes":[[.1,.2],[.2,.2]],"weights":[.2,.3]}
        with patch.object(es.PairSystem,"solve",return_value=None):
            self.assertIsNone(warm.fit_sources(up,lo,5,1.,cap=4))

    def test_catalog_provenance(self):
        import embedded_economy
        up=dict(id="high",domain="square",dimension=2,degree=5,points=1,
                quality="PI",nodes=[[0.,0.,4.]])
        lo=dict(id="low",domain="square",dimension=2,degree=3,points=1,
                quality="PI",nodes=[[0.,0.,4.]])
        result=object()
        with patch.object(embedded_economy,"working_choices",return_value=(("up",up,1),("lo",lo,1))), \
                patch.object(warm,"fit_sources",return_value=result):
            found,source=warm.search_catalog(ROOT/"rules","square",5,1.,42,1)
        self.assertIs(found,result)
        self.assertEqual((source[0],source[2],source[1]["id"],source[3]["id"]),("up","lo","high","low"))


if __name__=="__main__":
    unittest.main()
