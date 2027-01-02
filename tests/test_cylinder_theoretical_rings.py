"""Reflected ring geometry and a seeded low-degree fixed-density fit."""
import sys
import time
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"code"))
from cylinder_theoretical_rings import expand, fit
from round_volume_warm import verify

class CylinderTheoreticalRingsTest(unittest.TestCase):
    def test_reflected_geometry(self):
        points=expand(np.array([[.4,.3],[0.,.6],[.7,0.]]),
                      np.array([4,1,6]),np.array([False,False,True]),
                      np.array([0.,0.,np.pi/6]))
        self.assertEqual(len(points),16)
        for factor in ([1,-1,1],[-1,1,1],[1,1,-1]):
            reflected=points*np.array(factor)
            self.assertLess(np.max(np.min(np.linalg.norm(points[:,None,:]-reflected[None,:,:],axis=2),axis=1)),1e-14)
    def test_seeded_degree_three(self):
        orders=np.array([4,1])
        mid=np.array([True,False])
        phase=np.array([0.,0.])
        X,err=fit(3,orders,mid,phase,np.random.default_rng(323),time.monotonic()+3)
        self.assertIsNotNone(X)
        self.assertLess(err,1e-12)
        points=expand(X,orders,mid,phase)
        rho=np.sqrt((1-(points[:,:2]**2).sum(1))*(1-points[:,2]**2))
        weights=2*np.pi*rho/rho.sum()
        ok,res,margin=verify("cylinder",3,points,weights)
        self.assertTrue(ok)
        self.assertLess(res,1e-13)
        self.assertGreater(margin,0)
