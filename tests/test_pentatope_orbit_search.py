"""Tests for the native pentatope S5 orbit search."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize._numdiff import approx_derivative

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import pentatope_orbit_search as p


def test_analytic_jacobian_and_compiled_basis():
    problem = p.Problem(5,(1,2,3),p.Pentatope(5))
    x = problem.initial(np.random.default_rng(42))
    res,jac=problem.evaluate(x)
    expected=approx_derivative(lambda vec:problem.evaluate(vec)[0],x,method='3-point')
    np.testing.assert_allclose(jac,expected,rtol=3e-6,atol=2e-8)
    lam,_=p.decode(x[1:2],problem.mult[0])
    if p._invariant_fast is not None:
        v0,g0=p._invariant(lam,problem.exps)
        v1,g1=p._invariant_fast(lam,problem.exps)
        np.testing.assert_allclose(v0,v1,rtol=2e-14,atol=1e-18)
        np.testing.assert_allclose(g0,g1,rtol=2e-14,atol=1e-18)
        assert p._invariant_fast.nopython_signatures


def test_low_degree_search(tmp_path):
    import json
    import numpy as np
    from rule_io import unpack_rule
    assert p.main(['--degree','2','--points','5','--seed','44','--starts','5','--out',str(tmp_path)])==0
    path=next(tmp_path.glob('CA-T4-02-5-PI-MSYM.json'))
    r=unpack_rule(json.loads(path.read_text()))
    X,W=np.array(r['nodes']),np.array(r['weights'])
    assert p.margin('pentatope',X)>0
    assert np.min(W)>0
    assert p.moment_residual('pentatope',2,X,W)<1e-11
