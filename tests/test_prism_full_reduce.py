"""Bounded regression tests for exact-target prism orbit reduction and checkpoints."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"), str(ROOT/"tools")]
import prism_full_reduce as prism
from rule_io import load_rule
from rule_paths import domain_directory


class PrismReductionTests(unittest.TestCase):
    def rule(self, family, domain, degree):
        return next(domain_directory(ROOT/"rules",family,domain).glob(f"CA-*-{degree:02d}-*.json"))

    def test_analytic_invariants_match_independent_product(self):
        r = load_rule(self.rule("minimal_fully_symmetric", "triangle", 9))
        rows = prism.product(r,9)
        powers = np.array([(i,j,k) for i in range(5) for j in range(4) for k in range(5)
                           if 2*i+3*j+2*k <= 9])
        np.testing.assert_allclose(prism.invariant_moments(rows,powers), prism.exact_invariant_moments(powers), rtol=2e-14, atol=1e-14)

    def test_proven_warm_orbits_reconstruct_compact_rule(self):
        r = load_rule(self.rule("diallo_worku_2026", "prism", 13))
        rows = prism.orbit_rows(r)
        x,w = prism.expand(rows)
        self.assertEqual(len(w), r["points"])
        self.assertGreater(w.min(), 0)
        self.assertLess(prism.moment_residual("prism",13,x,w), 3e-14)

    def test_smaller_orbit_replacements_preserve_or_increase_parameter_count(self):
        rows = np.array([[.15,.25,.60,.4,1.]])
        swaps = [r for r in prism.candidates(rows) if len(r) == 2]
        self.assertTrue(swaps)
        for trial in swaps:
            self.assertLess(len(prism.expand(trial)[1]),12)
            dof = sum(1+int(z!=0)+int(a!=b)+int(b!=c) for a,b,c,z,w in trial)
            self.assertGreaterEqual(dof,4)
            np.testing.assert_allclose(trial[:,:3].sum(axis=1),1.)
            self.assertAlmostEqual(trial[:,4].sum(),1.)

    def test_deadline_keeps_checked_checkpoint_and_no_raw_product(self):
        source = self.rule("minimal_fully_symmetric", "triangle", 9)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # Analytic low-degree compact subset is saved before the deadline.
            prism.main([str(source), "--degree", "3", "--out", tmp, "--time-limit", "0.000001"])
            result, = out.glob("CA-*.json")
            rule = load_rule(result)
            self.assertEqual(rule["points"],8)
            self.assertLess(prism.moment_residual("prism",3,np.asarray(rule["nodes"]),np.asarray(rule["weights"])),3e-14)
            # A second call can explicitly resume from the checkpoint, but
            # an expired budget must not emit an unchanged pretend result.
            resumed = out/"resume"
            prism.main(["--from-rule", str(result), "--degree", "3", "--out", str(resumed), "--time-limit", "0.000001"])
            self.assertFalse(list(resumed.glob("CA-*.json")))
            cold = out/"cold"
            prism.main([str(self.rule("minimal_fully_symmetric", "triangle", 5)), "--degree", "5",
                        "--out", str(cold), "--time-limit", "0.000001"])
            self.assertFalse(list(cold.glob("CA-*.json")))

    def test_actual_small_compact_reduction(self):
        source = self.rule("minimal_fully_symmetric", "triangle", 5)
        with tempfile.TemporaryDirectory() as tmp:
            prism.main([str(source), "--degree", "5", "--out", tmp, "--time-limit", "5", "--max-attempts", "8"])
            results = [load_rule(p) for p in Path(tmp).glob("CA-*.json")]
            self.assertTrue(results)
            best = min(results,key=lambda r:r["points"])
            self.assertLess(best["points"], 21)
            self.assertLess(prism.moment_residual("prism",5,np.asarray(best["nodes"]),np.asarray(best["weights"])),3e-14)
