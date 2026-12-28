"""A perturbed eight-node tensor rule converges with fixed density weights."""
import itertools
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import cube_theoretical_pair_refit as search

def test_perturbed_cube():
    a=1/np.sqrt(3)
    X=np.array([(a,b,c) for b,c in itertools.product((-a,a),repeat=2)])
    th=np.arccos(X)+np.random.default_rng(42).normal(0,.01,X.shape)
    result=search.fit(th,3,time.monotonic()+10,100)
    assert result is not None
    _,X,w=result
    assert np.array_equal(X[:4],-X[4:])
    assert search.atlas.theoretical_weight_deviation('cube',X,w)<1e-14
    assert search.atlas.moment_residual('cube',3,X,w)<1e-12
