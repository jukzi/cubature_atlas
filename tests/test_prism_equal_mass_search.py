"""Regression for fixed equal weights and integer orbit mass allocation."""
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
import prism_equal_mass_search as search

def test_mass_allocation_and_refit():
    rows=np.array([[.18,.18,.64,.60,1.]])
    trial=search.augment(rows,12,np.random.default_rng(42),"EQW")
    assert len(search.expand(trial)[1])==12
    sys=search.System(2)
    sol=search.fit(sys,rows,"EQW",time.monotonic()+10,100)
    assert sol is not None
    _,X,W=sol
    assert len(W)==6 and np.ptp(W)==0
    assert search.atlas.moment_residual("prism",2,X,W)<1e-12
