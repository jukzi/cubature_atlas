"""Positive gap prescribed-weight fit on a small prism tensor rule."""
import sys
import time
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
