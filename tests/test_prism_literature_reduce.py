"""Regression tests for interior prism continuation and orbit replacement."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import prism_literature_reduce as reduce
from rule_io import load_rule


class PrismLiteratureReduceTests(unittest.TestCase):
    def test_interior_map_and_derivative_with_fixed_mass(self):
        rows = np.array([[.2, .3, .4, .45], [.4, .1, 0., .25], [.25, .6, .75, .3]])
        pairs = np.array([True, False, True])
        v = reduce.encode(rows, pairs)
        np.testing.assert_allclose(reduce.decode(v, pairs, None, 0.), rows, atol=1e-14)
        s = reduce.mirror.System(5, True)
        for index in (None, 0, 1):
            mass = rows[index, 3] * .6 if index is not None else 0.
            r = reduce.decode(v, pairs, index, mass)
            J, active = reduce.mirror_jacobian(s, r, pairs, index)
            d = np.zeros_like(v)
            step = np.arange(1, active.sum() + 1) * 1e-7
            d[active] = step
            delta = (s.residual(reduce.decode(v + d, pairs, index, mass))
                     - s.residual(reduce.decode(v - d, pairs, index, mass))) / 2
            np.testing.assert_allclose(delta, J @ step, rtol=2e-6, atol=1e-12)

    def test_orbit_demotions_preserve_intended_count(self):
        row = np.array([.15, .25, .6, .7, .3])
        rng = np.random.default_rng(42)
        for kind in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)):
            new = reduce.new_orbit(row, kind, rng, .075)
            self.assertEqual(reduce.orbit_type(new), kind)
            nodes, weights = reduce.orthogonal.expand(new.reshape(1, -1))
            self.assertEqual(len(nodes), reduce.orbit_size(kind))
            np.testing.assert_allclose(weights.sum(), row[4])
        self.assertIn(((0, 1), (1, 0)), list(reduce.combinations_at_count(5)))

    def test_real_bounded_mirror_fit(self):
        source = ROOT / "rules/literature/3d/diallo_worku_2026/prism/CA-W3-05-16-PI-DW.json"
        with tempfile.TemporaryDirectory() as tmp:
            args = ["python", "--mode", "mirror", "--from-rule", str(source),
                    "--degree", "3", "--target", "15", "--seconds", "20",
                    "--tries", "6", "--out", tmp]
            old = sys.argv
            try:
                sys.argv = args
                reduce.main()
            finally:
                sys.argv = old
            out = list(Path(tmp).glob("CA-*.json"))
            self.assertTrue(out)
            rule = load_rule(out[0])
            self.assertLess(rule["points"], 16)
            X, W = np.array(rule["nodes"]), np.array(rule["weights"])
            self.assertGreater(W.min(), 0)
            self.assertGreater(reduce.atlas.margin("prism", X), 0)
            self.assertLess(reduce.atlas.moment_residual("prism", 3, X, W), 3e-14)
