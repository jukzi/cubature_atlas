"""Warm full-symmetric Ball seeds and bounded orbit-reduction ordering."""
import tempfile
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import ball_harmonic_search as h
from rule_io import write_rule
import verify_rigorous as vr


class BallWarmSourceTests(unittest.TestCase):
    def make_rule(self,folder,degree,kind,params,status="proven"):
        ob=[h.bs.Orbit(kind,params,1/h.bs.TYPES[kind][2])]
        X,W=h.bs.expand(ob)
        N=len(W)
        r=dict(id=f"CA-B3-{degree:02d}-{N}-PI-MSYM",domain="ball",
               family="minimal_fully_symmetric",dimension=3,degree=degree,
               points=N,quality="PI",origin="found",status=status,
               nodes=X.tolist(),weights=W.tolist())
        path=folder/(r["id"]+".json")
        write_rule(path,r)
        return path

    def test_find_proven_higher_full_sources_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            self.make_rule(folder,1,"center",[])
            p=self.make_rule(folder,3,"axis",[np.sqrt(3/5)])
            proposed=self.make_rule(folder,5,"aaa",[.42],"proposed")
            # A status label alone is not proof readiness.
            self.assertFalse(h.higher_warm_sources(1,[folder]))
            proof=vr.check_rule(p)
            ok_stored,ok_exist=vr.verdict(proof)
            self.assertTrue(ok_stored and ok_exist)
            proof.update(ok_stored=ok_stored,ok_exist=ok_exist)
            p.with_suffix(".proof").write_text(json.dumps(proof))
            candidates=h.higher_warm_sources(1,[folder,folder])
            self.assertEqual(len(candidates),1)
            ob,_,path,r=candidates[0]
            self.assertEqual(path,p)
            self.assertEqual(r["status"],"proven")
            self.assertEqual(h.count(ob),6)
            self.assertIsNotNone(h.validated(1,ob))
            self.assertFalse(h.higher_warm_sources(1,[folder],[p,proposed]))
            # A stale sidecar for modified stored coordinates must not be used.
            data=json.loads(p.read_text())
            data["nodes"][0][0]+=1e-5
            p.write_text(json.dumps(data))
            self.assertFalse(h.higher_warm_sources(1,[folder]))

    def test_reduction_order_and_dof_guard(self):
        ob=[h.bs.Orbit("axis",[.5],.1),
            h.bs.Orbit("aaa",[.2],.01),
            h.bs.Orbit("abc",[.3,.4,.5],.001)]
        large=list(h.reduction_moves(ob,3,"large"))
        self.assertTrue(large)
        self.assertEqual(h.count(large[0]),14) # remove the 48-point orbit
        light=list(h.reduction_moves(ob,3,"light"))
        self.assertEqual(h.count(light[0]),14) # smallest total mass orbit
        self.assertTrue(all(sum(1+len(o.params) for o in x)>=3 for x in large+light))
        self.assertFalse(list(h.reduction_moves(ob,20,"large")))


if __name__=="__main__":
    unittest.main()
