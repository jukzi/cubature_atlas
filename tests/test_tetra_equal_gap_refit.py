"""Regression for fixed equal weights and positive orbit gaps."""
import time
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from tetra_equal_gap_refit import fit
import sym_elim as se
from tetra_orbit_chain import AnalyticTetraBasis, build_invariant_blocks


def test_tetrahedral_four_point_rule():
    group = se.make_group(se.GENS["s4"])
    point = np.array([[.7, .1, .1]])
    nodes = np.unique(np.round([se.apply(g, point)[0] for g in group], 12), axis=0)
    weights = np.full(len(nodes), 1 / (6 * len(nodes)))
    orbits = se.decompose(group, nodes, weights)
    basis = AnalyticTetraBasis(2)
    blocks, count = build_invariant_blocks(group, basis, 42)
    solution = fit(group, basis, blocks, count, orbits, time.monotonic() + 10, 100)
    assert solution is not None
    _, nodes, weights = solution
    assert len(nodes) == 4
    assert np.ptp(weights) == 0
    assert np.min(se.bary(nodes)) > 0
    np.testing.assert_allclose(weights @ nodes**2, np.full(3, 1 / 60), atol=1e-14)
