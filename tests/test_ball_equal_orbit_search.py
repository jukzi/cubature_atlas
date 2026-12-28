"""Fixed-weight orbit search must solve coordinates without changing mass."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import ball_equal_orbit_search as search

def test_fixed_axis_rule():
    system=search.bh.HarmonicSystem(3)
    solution,error=search.fit(system,[search.bs.Orbit('axis',[.72],1/6)],maxeval=100)
    assert solution is not None
    assert error<1e-13
    X,W=search.bh.validated(3,solution)
    assert len(X)==6
    assert np.max(W)==np.min(W)
    assert np.allclose(np.sum(X*X,axis=1),.6,atol=1e-14)
