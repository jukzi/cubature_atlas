"""Fast regressions for the fixed-weight Ball family dispatcher."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import family_search as search
from ball_equal_warm_thin import paired_halves


class BallFixedRouteTests(unittest.TestCase):
    def make_job(self, root, family, degree, estimate):
        job = search.Search.__new__(search.Search)
        job.rows = []
        job.folder = root / search.ATLAS_FOLDERS[family]
        job.family = family
        job.dom = "ball"
        job.n = degree
        job.start = estimate
        job.lower = 1
        job.meta = {"tag": "EQW" if family == "equal_weights" else "TW"}
        job.args = SimpleNamespace(timeout=180, seed=42, tries=4)
        job.tmp = root
        job.best = None
        job.dominance_cap = None
        return job

    def fake_source(self, root, family, degree, count, symmetry):
        tag = "EQW" if family == "equal_weights" else "TW"
        path = root / search.ATLAS_FOLDERS[family] / "ball" / f"CA-B3-{degree:02d}-{count}-PI-{tag}.json"
        data = dict(id=path.stem, family=family, domain="ball", degree=degree,
                    points=count, quality="PI", symmetry=symmetry, weights=[1., 1.],
                    nodes=[[.2, 0, 0], [-.2, 0, 0]])
        return search.Entry(path, degree, count, "PI"), data

    def test_pair_route_uses_higher_source_above_cold_ladder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self.make_job(root, "equal_weights", 17, 553)
            row, source = self.fake_source(root, job.family, 19, 882, "none")
            job.rows = [row]
            with (patch.object(search, "RULES", root), patch.object(search, "catalog", return_value=[]),
                  patch.object(search, "load_rule", return_value=source),
                  patch("prepare_pr_rules.is_proven_and_ready", return_value=True),
                  patch.object(job, "run", side_effect=lambda *a, **k: setattr(job, "best", row.path)) as run):
                job.ball_fixed_search()
            run.assert_called_once()
            args = run.call_args.args
            self.assertEqual(args[0], "ball_equal_warm_thin.py")
            self.assertIn(row.path, args)
            self.assertEqual(args[args.index("--points")+1], 780)
            self.assertEqual(job.dominance_cap, 881)

    def test_degree23_full_symmetry_warm_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self.make_job(root, "equal_weights", 23, 1669)
            row, source = self.fake_source(root, job.family, 25, 2142, "full")
            job.rows = [row]
            with (patch.object(search, "RULES", root), patch.object(search, "catalog", return_value=[]),
                  patch.object(search, "load_rule", return_value=source),
                  patch("prepare_pr_rules.is_proven_and_ready", return_value=True),
                  patch.object(job, "run", side_effect=lambda *a, **k: setattr(job, "best", row.path)) as run):
                job.ball_fixed_search()
            self.assertEqual(run.call_args.args[0], "ball_equal_gap_search.py")
            self.assertIn("--largest-first", run.call_args.args)
            self.assertEqual(job.dominance_cap, 2141)

    def test_theoretical_weights_copy_sibling_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self.make_job(root, "theoretical_weights", 17, 553)
            row, source = self.fake_source(root, "equal_weights", 17, 732, "central")
            row.path.parent.mkdir(parents=True)
            row.path.write_text("source", encoding="utf8")
            with (patch.object(search, "RULES", root), patch.object(search, "catalog", return_value=[row]),
                  patch.object(search, "load_rule", return_value=source),
                  patch("prepare_pr_rules.is_proven_and_ready", return_value=True),
                  patch("prepare_pr_rules.copy_rule_text", return_value="copy") as copy,
                  patch.object(job, "consider", side_effect=lambda p: setattr(job, "best", p)),
                  patch.object(job, "run") as run):
                job.ball_fixed_search()
            run.assert_not_called()
            self.assertEqual(copy.call_args.args[2:], ("CA-B3-17-732-PI-TW", "theoretical_weights"))

    def test_cold_route_once_with_widely_spaced_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = self.make_job(root, "theoretical_weights", 23, 1669)
            with (patch.object(search, "RULES", root), patch.object(search, "catalog", return_value=[]),
                  patch.object(job, "run") as run):
                job.ball_fixed_search()
            run.assert_called_once()
            args = run.call_args.args
            self.assertEqual(args[0], "ball_equal_free_search.py")
            counts = args[args.index("--points")+1:args.index("--seed")]
            self.assertGreater(max(counts), 2 * min(counts) - 4)
            self.assertGreater(counts[0], min(counts))
            self.assertIn("theoretical_weights", args)

    def test_pairing_arbitrary_order(self):
        x = np.array([[.2, 0, 0], [-.2, 0, 0], [0, .3, 0], [0, -.3, 0]])
        self.assertEqual(len(paired_halves(x)), 2)
        x[0, 0] = .25
        self.assertIsNone(paired_halves(x))


if __name__ == "__main__":
    unittest.main()
