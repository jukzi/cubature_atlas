"""Reflected cone equal-mass ring regression."""
from pathlib import Path
import math
import sys
import time
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'tools')]
from cone_equal_rings_continue import angular_feasible, fit
from round_volume_warm import verify
from atlas_symmetry import best_symmetric_rule


class ConeEqualRingTest(unittest.TestCase):
    def test_decagon_frequency_activation(self):
        counts=np.array([10,10])
        self.assertTrue(angular_feasible(9,counts,np.zeros(2)))
        self.assertFalse(angular_feasible(10,counts,np.zeros(2)))
        self.assertTrue(angular_feasible(10,counts,np.array([0,math.pi/10])))

    def test_degree_three_pairs(self):
        counts=np.array([2,2,2,1])
        phases=np.array([math.pi/2,0,math.pi/2,0])
        start=np.array([[.59,.95],[.87,.833],[.70,.662],[0,.359]])
        X,error=fit(3,counts,phases,np.random.default_rng(42),time.monotonic()+3,start)
        self.assertLess(error,1e-11)
        pts=np.concatenate([np.c_[a*z*np.cos(theta+2*np.pi*np.arange(k)/k),a*z*np.sin(theta+2*np.pi*np.arange(k)/k),np.full(k,z)] for (a,z),theta,k in zip(X,phases,counts)])
        w=np.full(len(pts),math.pi/(3*len(pts)))
        ok,res,margin=verify('cone',3,pts,w)
        self.assertTrue(ok)
        self.assertLess(res,1e-12)
        self.assertGreater(margin,0)
        self.assertTrue(best_symmetric_rule(dict(domain='cone',nodes=pts.tolist(),weights=w.tolist())))


if __name__=='__main__':
    unittest.main()
