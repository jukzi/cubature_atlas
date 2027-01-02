"""Small regressions for numerical-failure isolation in fixed-mass orbit search."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import gaussian_equal_orbits as ge
from rule_io import load_rule


class GaussianEqualOrbitRecoveryTests(unittest.TestCase):
    def arguments(self, out):
        return ["--domain", "plane_gauss", "--degree", "3", "--min-n", "4",
                "--max-n", "4", "--seconds", "30", "--out", str(out)]

    def test_svd_failure_does_not_prevent_later_valid_rule(self):
        # The second real axial configuration integrates degree three exactly.
        good = SimpleNamespace(x=np.array([1.0]))
        with tempfile.TemporaryDirectory() as out:
            log = io.StringIO()
            with patch.object(ge, "layouts", return_value=iter([[(1,)], [(1,)]])), \
                 patch.object(ge, "least_squares", side_effect=[np.linalg.LinAlgError("SVD did not converge"), good]) as solver, \
                 contextlib.redirect_stdout(log):
                ge.main(self.arguments(out))
            self.assertEqual(solver.call_count, 2)
            result = load_rule(Path(out) / "CA-E2-03-4-PI-EQW.json")
            self.assertEqual(result["points"], 4)
            self.assertIsNotNone(ge.validated("plane_gauss", 3, np.array(result["nodes"]),
                                             np.asarray(result["weights"])/ge.atlas.VOL["plane_gauss"],
                                             "PI", "equal_weights"))
            self.assertIn("trying next layout", log.getvalue())

    def test_all_numerical_failures_remain_technical_failure(self):
        with tempfile.TemporaryDirectory() as out:
            with patch.object(ge, "layouts", return_value=iter([[(1,)], [(1,)]])), \
                 patch.object(ge, "least_squares", side_effect=np.linalg.LinAlgError("SVD did not converge")), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "no valid numerical orbit fit completed"):
                    ge.main(self.arguments(out))
            self.assertEqual(list(Path(out).iterdir()), [])

    def test_unrelated_error_not_swallowed(self):
        with tempfile.TemporaryDirectory() as out:
            with patch.object(ge, "layouts", return_value=iter([[(1,)]])), \
                 patch.object(ge, "least_squares", side_effect=ValueError("unexpected configuration")):
                with self.assertRaisesRegex(ValueError, "unexpected configuration"):
                    ge.main(self.arguments(out))

    def test_nonfinite_jacobian_rejected_before_optimizer_acceptance(self):
        with patch.object(ge, "invariant_system",
                          return_value=(np.zeros(2), np.full((2, 2), np.nan))):
            with self.assertRaisesRegex(FloatingPointError, "nonfinite invariant"):
                ge.fit_layout([(1,)], 2, 3, 4, ge.equations(2, 3),
                              np.random.default_rng(42))


    def test_residue_reachability_matches_exact_small_dynamic_program(self):
        for d in (2, 3, 4):
            sizes = {ge.orbit_size(d, p) for p in ge.orbit_types(d) if p}
            direct = [True] + [False]*300
            for n in range(1, len(direct)):
                direct[n] = any(s <= n and direct[n-s] for s in sizes)
            compact = ge.reachable_counts(d, 10**9)
            self.assertEqual(direct, [compact[n] for n in range(len(direct))])
            self.assertLessEqual(len(compact.minimum), min(sizes))

    def test_balanced_layouts_exact_counts_and_mixed_shapes(self):
        for d, n in ((3, 701), (4, 1201)):
            reach = ge.reachable_counts(d, n)
            need = len(ge.equations(d, 9))-1
            first = list(ge.balanced_layouts(d, n, need, 9, np.random.default_rng(42), reach, attempts=20))
            second = list(ge.balanced_layouts(d, n, need, 9, np.random.default_rng(42), reach, attempts=20))
            self.assertEqual(first, second)
            self.assertGreater(len(first), 3)
            self.assertEqual(len(set(first)), len(first))
            for layout in first:
                self.assertEqual(ge.layout_points(d, layout), n)
                self.assertEqual(layout.count(()), 1)
                self.assertGreaterEqual(sum(map(len, layout)), need)
                self.assertEqual(max(map(sum, layout)), d)
            self.assertGreater(max(len(set(layout)) for layout in first), 4)

    def test_warm_replication_preserves_counts_with_single_center(self):
        d = 3
        source = [(), (1,), (3,), (1, 1, 1)]
        values = np.array([.01, .5, .2, .8, .2, .4, .5, .6, .59])
        rule = {"points": ge.layout_points(d, source), "degree": 7}
        with patch.object(ge, "starts_from_rule", return_value=(source, values, rule)):
            trials = list(ge.replicated_warm_trials(Path("seed.json"), d, 9, 100, 200,
                                                   np.random.default_rng(43), 10))
        self.assertTrue(trials)
        for n, layout, z, _ in trials:
            self.assertEqual(ge.layout_points(d, layout), n)
            self.assertEqual(layout.count(()), 1)
            _, offsets = ge.parameters(layout, d)
            masses = [z[i+len(shape)] for i, shape in zip(offsets, layout)]
            self.assertAlmostEqual(sum(masses), 1)
            self.assertTrue(np.all(z > 0))

    def test_balanced_schedule_preserves_legacy_fallback(self):
        args = SimpleNamespace(domain="space_gauss", min_n=63, max_n=63, warm_rule=None)
        legacy = [(), (1,), (3,), (1, 1, 1)]
        with patch.object(ge, "warm_source", return_value=None), \
             patch.object(ge, "balanced_layouts", return_value=iter([])), \
             patch.object(ge, "layouts", return_value=iter([legacy])):
            trials = list(ge.search_trials(args, 3, 9, ge.equations(3, 9),
                                           np.random.default_rng(44), float("inf")))
        self.assertEqual(trials, [(63, legacy, None, None)])


    def test_refine_checked_equal_weight_orbits(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "CA-E2-03-8-PI-EQW.json"
            x = np.concatenate([r*np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
                                for r in (np.sqrt(.5), np.sqrt(1.5))])
            record = dict(id=source.stem, family='equal_weights', domain='plane_gauss',
                          degree=3, dimension=2, points=8, quality='PI',
                          nodes=x.tolist(), weights=[ge.atlas.VOL['plane_gauss']/8]*8,
                          origin='found', status='proposed', author='Test', method='Two axial shells.')
            ge.write_rule(source, record)
            out = folder / "result"
            args = ["--domain", "plane_gauss", "--degree", "3", "--min-n", "4", "--max-n", "8",
                    "--seconds", "10", "--seed", "42", "--refine-rule", str(source), "--out", str(out)]
            with contextlib.redirect_stdout(io.StringIO()):
                ge.main(args)
            result = load_rule(out / "CA-E2-03-4-PI-EQW.json")
            self.assertEqual(result['points'], 4)
            self.assertIsNotNone(ge.validated('plane_gauss', 3, np.asarray(result['nodes']),
                                             np.asarray(result['weights'])/ge.atlas.VOL['plane_gauss'], 'PI', 'equal_weights'))
            self.assertIn('Two axial shells.', result['method'])


if __name__ == "__main__":
    unittest.main()
