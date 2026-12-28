"""Polar angle stability in the independent harmonic checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from sphere_free_search import angles

class SphereAngleTests(unittest.TestCase):
    def test_poles(self):
        for theta in (0.,1e-9,1e-7,.1,1.,np.pi-1e-7,np.pi):
            X=np.array([[np.sin(theta),0.,np.cos(theta)]])
            t,p=angles(X)
            self.assertAlmostEqual(t[0],theta,places=14)
