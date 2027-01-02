"""Positive gap prescribed-weight fit on a small prism tensor rule."""
import sys
import time
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import prism_fixed_gap_search as search

def test_prescribed_weights():
    system=search.System(2)
    for mode in ('TW','EQW'):
        rows=np.array([[.18,.18,.64,.60,1.]])
        sol=search.fit(system,rows,mode,time.monotonic()+10,100)
        assert sol is not None
        _,X,W=sol
        assert len(W)==6 and np.max(W)-np.min(W)<1e-14
        assert search.atlas.moment_residual('prism',2,X,W)<1e-12

class PrismFixedOrbitSeparationTest(unittest.TestCase):
    def test_repels_nearby_orbit_representatives(self):
        # Two distinct centroid/vertical pairs, initially nearly coincident.
        # Degree one leaves free axial coordinates to resolve the collision.
        system = search.System(1)
        rows = np.array([[1/3, 1/3, 1/3, .5, 1.],
                         [1/3, 1/3, 1/3, .5001, 1.]])
        sol = search.fit(system, rows, 'EQW', time.monotonic()+3, 100, orbit_sep=.01)
        assert sol is not None
        reps, X, W = sol
        assert abs(reps[0, 3]-reps[1, 3]) >= .01-1e-12
        assert len(X) == 4
        assert search.atlas.moment_residual('prism', 1, X, W) < 1e-12
        assert np.ptp(W) == 0
