"""Regression tests for local prism and underdetermined ball warm starts."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import ball_harmonic_search as ball
import family_search as driver


class PrismBallWarmTests(unittest.TestCase):
    def test_local_prism_degree_elevation_and_edited_source(self):
        # Both published local proposals are independently checked; neither
        # has a proof. The newest valid lower grade should seed the next one.
        family = "minimal_fully_symmetric"
        original = driver.family_directory(driver.RULES, family)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "rules"
            folder = root / "atlas/sym/PI"
            domain = folder / "prism"
            domain.mkdir(parents=True)
            for name in ("family.json", "check.py"):
                shutil.copyfile(original / name, folder / name)
            paths = []
            for n in (1, 3):
                path = next((original / "prism").glob(f"CA-W3-{n:02d}-*-PI-MSYM.json"))
                row = json.loads(path.read_text())
                row["status"] = "proposed"
                path = domain / path.name
                path.write_text(json.dumps(row), encoding="utf8")
                paths.append(path)
            opts = SimpleNamespace(tries=1, seed=42, timeout=180, solver="auto", starter="auto")
            with patch.object(driver, "RULES", root), patch.object(driver.family_checks, "RULES", root):
                job = driver.Search(folder, "prism", 5, opts, Path(d))
                job.prism_compact_cap = 100
                with patch.object(job, "run") as run:
                    self.assertTrue(job.prism_compact_warm())
                    args = run.call_args.args
                    self.assertEqual(args[args.index("--from-rule") + 1], paths[1])
                    self.assertGreaterEqual(args[args.index("--target") + 1], 8)
                    self.assertIsNone(job.best)
                    self.assertIsNone(job.symmetric_cap)
                # Change the numeric source while retaining its proposed
                # status/symmetry labels. The cache must not trust it.
                row = json.loads(paths[1].read_text())
                row["nodes"][0][0] += .1
                paths[1].write_text(json.dumps(row), encoding="utf8")
                with patch.object(job, "run") as run:
                    self.assertTrue(job.prism_compact_warm())
                    args = run.call_args.args
                    self.assertEqual(args[args.index("--from-rule") + 1], paths[0])

    def test_high_degree_search_uses_local_q59_instead_of_proven_q47(self):
        family = "minimal_fully_symmetric"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "rules"
            folder = root / "atlas/sym/PI"
            old = folder / "prism/CA-W3-47-6382-PI-MSYM.json"
            recent = folder / "prism/CA-W3-59-14762-PI-MSYM.json"
            old.parent.mkdir(parents=True)
            data = {}
            for p, degree, points, status in ((old, 47, 6382, "proven"),
                                               (recent, 59, 14762, "proposed")):
                data[p] = dict(id=p.stem, family=family, domain="prism", quality="PI",
                               symmetry="full", degree=degree, points=points, status=status)
                p.write_text(json.dumps(data[p]), encoding="utf8")
            job = driver.Search.__new__(driver.Search)
            job.n = 61
            job.family = family
            job.prism_compact_cap = 16000
            job.symmetric_cap = None
            job.lower = 6000
            job.start = 14000
            job.count = job.best = None
            job.args = SimpleNamespace(tries=1, seed=42, timeout=180)
            with patch.object(driver, "RULES", root), \
                 patch.object(driver, "domain_rule_files", return_value=[old, recent]), \
                 patch.object(driver, "load_rule", side_effect=data.__getitem__), \
                 patch("prepare_pr_rules.is_proven_and_ready", side_effect=lambda p: p == old), \
                 patch.object(driver, "numerical_prism_warm_ready", return_value=True), \
                 patch.object(job, "run") as run:
                job.prism_compact_warm()
                args = run.call_args.args
                self.assertEqual(args[args.index("--from-rule") + 1], recent)
                self.assertEqual(args[args.index("--target") + 1], 14762)

    def test_ball_underparameterized_warm_layout_is_extended_within_ram(self):
        ob = [ball.bs.Orbit("axis", [.6], .1), ball.bs.Orbit("aaa", [.25], .05)]
        user_equations = 20
        old_mass = sum(map(ball.mass, ob))
        with patch.object(ball, "memory_limit", return_value=10**5):
            trial = ball.extend_warm_layout(ob, user_equations, 42)
        self.assertIsNotNone(trial)
        self.assertGreaterEqual(ball.layout_budget(trial, user_equations)[0], user_equations)
        self.assertAlmostEqual(sum(map(ball.mass, trial)), old_mass)
        self.assertAlmostEqual(sum(map(ball.mass, ob)), old_mass)
        x, w = ball.bs.expand(trial)
        self.assertTrue(np.all(w > 0))
        self.assertTrue(np.all(np.linalg.norm(x, axis=1) < 1))
        self.assertEqual(ball.atlas.rule_symmetry_key(dict(domain="ball", nodes=x, weights=w)), "full")
        self.assertEqual(len(np.unique(x, axis=0)), len(x))
        with patch.object(ball, "memory_limit", return_value=10):
            self.assertIsNone(ball.extend_warm_layout(ob, user_equations, 42))


if __name__ == "__main__":
    unittest.main()
