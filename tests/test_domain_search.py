"""Contract checks for the bounded domain search entry point."""
import argparse
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import domain_search as ds
import family_search as fs
from rule_io import load_rule, write_rule


class DomainSearchTests(unittest.TestCase):
    def test_canonical_pi_and_po_identity(self):
        for leaf, quality in (("PI", "PI"), ("PO", "PO")):
            folder = ds.RULES / "atlas" / "asym" / leaf / "triangle"
            family, domain, canonical = ds.identify(folder)
            self.assertEqual(family, fs.PI[:-2] + quality)
            self.assertEqual(domain, "triangle")
            self.assertEqual(canonical, folder.parent)

    def test_inclusive_cap_and_strict_improvement(self):
        with patch.object(fs, "catalog", return_value=[]):
            self.assertEqual(ds.improvement_cap(Path("."), "triangle", fs.PI, 5, 12), 12)
        row = fs.Entry(Path("candidate.json"), 5, 10, "PI")
        with patch.object(fs, "catalog", return_value=[row]):
            self.assertEqual(ds.improvement_cap(Path("."), "triangle", fs.PI, 5, 12), 9)
            self.assertEqual(ds.improvement_cap(Path("."), "triangle", fs.PI, 4, 12), 12)

    def test_embedded_cap_counts_union(self):
        row = fs.Entry(Path("candidate.json"), 5, 10, "PI")
        rule = {"points": 10, "embedding": {"points": 5, "extra_nodes": [[0, 0, .1]]}}
        with patch.object(fs, "catalog", return_value=[row]), patch.object(ds, "load_rule", return_value=rule):
            self.assertEqual(ds.cost(rule, "embedded"), 11)
            self.assertEqual(ds.improvement_cap(Path("."), "triangle", "embedded", 5, 12), 10)

    def test_positive_candidate_above_requested_cap_not_accepted(self):
        job = fs.Search.__new__(fs.Search)
        job.n, job.dom, job.family, job.quality = 3, "triangle", fs.PI, "PI"
        job.max_points, job.upper = 3, 10
        job.count, job.best = None, None
        job.dominance_cap = job.boundary_cap = job.symmetric_cap = None
        with patch.object(fs.family_checks, "check_file") as check:
            job.consider(Path("CA-T2-03-4-PI-MPC.json"))
            check.assert_not_called()
        self.assertIsNone(job.best)

    def test_checkpoint_retains_prior_seed_and_wrapper_command(self):
        folder = ds.RULES / "atlas/asym/PI/triangle"
        rule = dict(
            id="CA-T2-01-1-PI-MPC", family=fs.PI, domain="triangle", degree=1,
            points=1, quality="PI", nodes=[[1/3, 1/3]], weights=[.5],
            reproduce=dict(script="code/source.py", seed=5, command="python code/source.py"),
        )
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            options = argparse.Namespace(folder=folder, degree=1, max_points=1, seed=7,
                                         seconds=3, tries=1, out=p)
            candidate = p / "candidate.json"
            target = p / "checkpoint"
            write_rule(candidate, rule)
            ds.checkpoint_rule(candidate, target, folder.parent, "triangle", fs.PI, 1, 1, options)
            out = load_rule(target)
            self.assertEqual(out["reproduce"]["seed"], [5, 7])
            self.assertTrue(out["reproduce"]["command"].startswith("python code/source.py && "))
            self.assertIn("--max-points 1", out["reproduce"]["command"])
            self.assertIn("--seconds 3", out["reproduce"]["command"])
            self.assertEqual(out["status"], "proposed")
            self.assertEqual(out["nodes"], rule["nodes"])

    def test_checkpoint_exact_copy_retains_source_reproduction(self):
        folder = ds.RULES / "atlas/sym/theoretical_weights/triangle"
        replay = dict(script="code/source.py", seed=5, command="python code/source.py")
        rule = dict(
            id="CA-T2-01-1-PI-STW", family="symmetric_theoretical_weights",
            domain="triangle", degree=1, points=1, quality="PI",
            nodes=[[1/3, 1/3]], weights=[.5], reproduce=replay,
            copied_from="rules/atlas/sym/equal_weights/triangle/CA-T2-01-1-PI-SEQW.json",
        )
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            options = argparse.Namespace(folder=folder, degree=1, max_points=1, seed=7,
                                         seconds=3, tries=1, out=p)
            candidate = p / "candidate.json"
            target = p / "checkpoint"
            write_rule(candidate, rule)
            ds.checkpoint_rule(candidate, target, folder.parent, "triangle",
                               rule["family"], 1, 1, options)
            out = load_rule(target)
            self.assertEqual(out["reproduce"], replay)
            self.assertEqual(out["copied_from"], rule["copied_from"])
            self.assertEqual(out["nodes"], rule["nodes"])
            self.assertEqual(out["status"], "proposed")

    def test_unsupported_symmetric_interpolation_grade(self):
        with self.assertRaisesRegex(ValueError, "not a meaningful"):
            ds.ensure_supported("symmetric_interpolation", "ball", 3)
        with self.assertRaisesRegex(ValueError, "not a meaningful"):
            ds.ensure_supported("symmetric_interpolation", "pyramid", 3)
        with self.assertRaisesRegex(ValueError, "no implemented solver"):
            ds.ensure_supported("symmetric_interpolation", "pyramid", 8)

    def test_unused_id_for_embedded_same_upper_count(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            out = p / "out"
            out.mkdir()
            identifier = "CA-T2-03-3-PI-EMB"
            (p / (identifier + ".json")).touch()
            self.assertEqual(ds.unused_id({"id": identifier}, p, out), identifier + "-a")


if __name__ == "__main__":
    unittest.main()
