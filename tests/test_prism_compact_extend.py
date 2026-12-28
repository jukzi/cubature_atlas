"""Regression tests for the compact high-degree prism search route."""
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
import prism_compact_extend as compact
import prism_orthogonal_search as old
import family_search as driver


class PrismCompactTests(unittest.TestCase):
    def test_projected_basis_and_chain_rule(self):
        rows = np.array([[.15, .25, .6, .7, .3], [.2, .2, .6, 0., .4],
                         [1/3, 1/3, 1/3, .3, .3]])
        fast = compact.CompactSystem(9)
        prior = old.System(9)
        for actual, expected in zip(fast.evaluate(rows[:, :3], rows[:, 3]),
                                    prior.evaluate(rows[:, :3], rows[:, 3])):
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
        fit = compact.Fit(fast, rows)
        r, J = fit.eval(fit.v)
        d = np.random.default_rng(42).normal(size=len(fit.v))*1e-7
        np.testing.assert_allclose((fit.eval(fit.v+d, False)-fit.eval(fit.v-d, False))/2,
                                   J@d, rtol=1e-7, atol=1e-12)

    def test_compact_angular_extension_has_exact_orbit_count(self):
        src = compact.load_rule(ROOT/"rules/literature/3d/diallo_worku_2026/prism/CA-W3-27-1080-PI-DW.json")
        rows = old.orbits(src["nodes"], src["weights"])
        trial = compact.augment(rows, 1450, np.random.default_rng(42), "farthest")
        self.assertEqual(compact.count(trial), 1450)
        X,W = old.expand(trial)
        self.assertGreater(W.min(), 0.)
        self.assertGreater(compact.atlas.margin("prism",X), 0.)
        s = compact.CompactSystem(29)
        fit = compact.Fit(s,trial)
        self.assertEqual(s.K,495)
        self.assertGreater(len(fit.v),s.K)
        self.assertLess(compact.workspace_bytes(s,trial,len(fit.v)), 256*2**20)

    def test_high_degree_family_route_uses_compact_backend_only(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=180, solver="auto", starter="auto")
        for family in (driver.PI, "minimal_fully_symmetric"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as d:
                folder = Path(d)/family
                folder.mkdir()
                for name in ("family.json", "check.py"):
                    shutil.copyfile(driver.family_directory(driver.RULES,family)/name,folder/name)
                job = driver.Search(folder,"prism",29,opts,Path(d))
                src = driver.RULES/"literature/3d/diallo_worku_2026/prism/CA-W3-27-1080-PI-DW.json"
                with patch.object(driver.Search,"compatible_symmetric_incumbent"), \
                     patch.object(Path,"glob",return_value=[src]), patch.object(job,"run") as run:
                    if family == driver.PI:
                        job.free_search()
                    else:
                        job.symmetric()
                run.assert_called_once()
                args = run.call_args.args
                self.assertEqual(args[0],"prism_compact_extend.py")
                self.assertEqual(args[args.index("--from-rule")+1],src)
                self.assertLessEqual(args[args.index("--max-target")+1],int(job.start*1.10))
                self.assertEqual(args[args.index("--family")+1],family)


    def test_oversized_proved_same_grade_sibling_is_not_copied(self):
        opts = SimpleNamespace(tries=1, seed=42, timeout=180, solver="auto", starter="auto")
        for family in (driver.PI, "minimal_fully_symmetric"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as d:
                folder = Path(d)/family
                folder.mkdir()
                for name in ("family.json", "check.py"):
                    shutil.copyfile(driver.family_directory(driver.RULES,family)/name,folder/name)
                job = driver.Search(folder,"prism",29,opts,Path(d))
                original_cap = job.prism_compact_cap
                huge = Path(d)/"CA-W3-29-2406-PI-MSYM.json"
                with patch.object(Path,"glob",return_value=[huge]), \
                     patch.object(driver,"load_rule") as load:
                    job.compatible_symmetric_incumbent(require_full=family != driver.PI)
                load.assert_not_called()
                self.assertIsNone(job.best)
                self.assertIsNone(job.external_sym_source)
                self.assertEqual(job.prism_compact_cap,original_cap)
