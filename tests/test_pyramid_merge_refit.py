"""Check local orbit replacements and the invariant moment-ranking path."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import pyramid_elim as pe
import pyramid_merge_refit as merge


def test_merge_and_demotion_preserve_mass():
    start = pe.Rule("C4v", ["G", "G", "D"],
                    [[.31, .2, .3], [.32, .21, .3], [.4, .4, .6]], [.05, .06, .02])
    mass = start.size() @ start.w
    merged = merge.replace(start, [(0., 0, 1, "merge")], 1)
    demoted = merge.replace(start, [(0., 0, -1, "A")], 1)
    deleted = merge.replace(start, [(0., 0, -1, "delete")], 1)
    assert merged.points() == start.points() - 8
    assert demoted.points() == start.points() - 4
    assert deleted.points() == start.points() - 8
    np.testing.assert_allclose(merged.size() @ merged.w, mass)
    np.testing.assert_allclose(demoted.size() @ demoted.w, mass)
    np.testing.assert_allclose(deleted.size() @ deleted.w, mass - 8 * .05)
    assert start.points() == 20


def test_moment_ranking_includes_real_deletions():
    start = pe.Rule("C4v", ["G", "G", "D"],
                    [[.31, .2, .3], [.32, .21, .3], [.4, .4, .6]], [.05, .06, .02])
    solver = pe.Solver(3, "C4v", 1e-8)
    geometric = merge.candidates(start, solver, "geometry")
    moment = merge.candidates(start, solver, "moment")
    assert geometric and moment
    assert np.isfinite([c[0] for c in geometric]).all()
    assert np.isfinite([c[0] for c in moment]).all()
    assert any(c[3] == "delete" for c in moment)
    assert not any(c[3] == "delete" for c in geometric)
    for cost, i, j, typ in moment:
        replaced = merge.replace(start, [(cost, i, j, typ)], 1)
        gain = start.points() - replaced.points()
        assert gain > 0
        expected = np.linalg.norm(solver.residual(replaced) - solver.residual(start)) / gain
        np.testing.assert_allclose(cost, expected, atol=1e-14)
