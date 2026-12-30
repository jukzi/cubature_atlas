"""Axial finite reflection eligibility must not rely on group order."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from atlas_symmetry import best_symmetric_rule
from build_atlas import rule_filter_properties


def rule(dom, points):
    X = np.array(points,dtype=float)
    return dict(domain=dom,nodes=X,weights=np.ones(len(X)),quality="PI",symmetry="g8")


class AxialSymmetric(unittest.TestCase):
    def test_reflection_groups(self):
        points = np.array([(s,t,u) for s in (-1.,1.) for t in (-1.,1.) for u in (-.5,.5)])
        theta = .31
        R = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        points[:,:2] = points[:,:2]@R.T
        for dom in ("cylinder","torus"):
            self.assertTrue(best_symmetric_rule(rule(dom,points)))
            self.assertFalse(best_symmetric_rule(rule(dom,points[points[:,2]>0])))
        self.assertTrue(best_symmetric_rule(rule("cone",points[points[:,2]>0])))
        # A rotational-only pattern with differently oriented rings lacks a common vertical mirror.
        theta = np.arange(4)*np.pi/2
        twist = np.vstack([np.c_[np.cos(theta),np.sin(theta),np.full(4,.3)],
                           np.c_[np.cos(theta+.19),np.sin(theta+.19),np.full(4,.7)]])
        self.assertFalse(best_symmetric_rule(rule("cone",twist)))
        self.assertTrue(best_symmetric_rule(rule("cone",[[0,0,.25]])))
        self.assertTrue(best_symmetric_rule(rule("cylinder",[[0,0,0]])))
        self.assertFalse(best_symmetric_rule(rule("cylinder",[[0,0,.25]])))

    def test_filter_ignores_stale_pre_axial_cache(self):
        r = rule("torus",[[3,0,0],[-3,0,0]])
        r["_filter_base_v3"] = {"geometry":1,"weights":["positive"]}
        self.assertEqual(rule_filter_properties(r)["geometry"],2)


if __name__=="__main__":
    unittest.main()
