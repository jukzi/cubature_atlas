"""Unit tests for tools/prepare_pr_rules.py."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import prepare_pr_rules as ppr
from rule_io import content_sha, dumps_rule


class PreparePrRulesTests(unittest.TestCase):
    def test_should_minimize_rules(self):
        self.assertTrue(ppr.should_minimize("pi", "triangle", "PI"))
        self.assertTrue(ppr.should_minimize("po", "square", "PO"))
        self.assertTrue(ppr.should_minimize("pi", "tetra", "PI"))
        self.assertTrue(ppr.should_minimize("pi", "cube", "PI"))
        self.assertTrue(ppr.should_minimize("pi", "pyramid", "PI"))
        self.assertTrue(ppr.should_minimize("po", "pyramid", "PO"))
        self.assertFalse(ppr.should_minimize("literature", "triangle", "PI"))
        self.assertFalse(ppr.should_minimize("pi", "interval", "PI"))
        self.assertFalse(ppr.should_minimize("pi", "square", "NI"))
        self.assertFalse(ppr.should_minimize("po", "square", "NO"))
        self.assertFalse(ppr.should_minimize("own", "triangle", "PI", family="boundary_collocated"))
        self.assertFalse(ppr.should_minimize("own", "square", "PI", family="boundary_collocated"))
        self.assertTrue(ppr.should_minimize("own", "square", "PI", family="fully_symmetric"))

    def test_minimize_timeout_keeps_original_rule(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rule.json"
            text = dumps_rule({"id": "t", "domain": "cube", "dimension": 3, "quality": "PI", "degree": 1, "points": 1, "nodes": [[0.0, 0.0, 0.0]], "weights": [8.0]})
            path.write_text(text, encoding="utf8")

            def slow(cmd, cwd=None, timeout=None):
                self.assertIsNotNone(timeout)
                path.write_text("partial", encoding="utf8")
                raise subprocess.TimeoutExpired(cmd, timeout)

            with patch.object(ppr, "family_role", return_value="pi"), patch.object(ppr.subprocess, "run", side_effect=slow):
                self.assertFalse(ppr.minimize_rule_if_applicable(str(path), time_limit=1))
            self.assertEqual(path.read_text(encoding="utf8"), text)

    def test_finalize_rule_metadata_preserves_checksum_standard_and_indented(self):
        rule = {
            "id": "CA-T2-01-1-PI-MPC",
            "family": "minimal_pointcount_for_degree_n_PI",
            "domain": "triangle",
            "dimension": 2,
            "degree": 1,
            "points": 1,
            "quality": "PI",
            "status": "proposed",
            "nodes": [[1 / 3, 1 / 3]],
            "weights": [0.5],
        }
        with tempfile.TemporaryDirectory() as tmp:
            # Standard 1-space rule_io formatting without symmetry and with status="proposed"
            p1 = Path(tmp) / "r1.json"
            text1 = dumps_rule(rule).replace(' "symmetry": "full",\n', "")
            sha1 = content_sha(text1)
            p1.write_text(text1, encoding="utf8")
            self.assertTrue(ppr.finalize_rule_metadata(str(p1)))
            updated1 = p1.read_text(encoding="utf8")
            self.assertEqual(content_sha(updated1), sha1)
            parsed1 = json.loads(updated1)
            self.assertEqual(parsed1["symmetry"], "full")
            self.assertEqual(parsed1["status"], "proven")
            # Idempotent on second call
            self.assertFalse(ppr.finalize_rule_metadata(str(p1)))

            # Pretty-printed 2-space JSON (fallback path)
            p2 = Path(tmp) / "r2.json"
            raw_obj = {
                "id": "CA-T2-01-1-PI-MPC",
                "family": "minimal_pointcount_for_degree_n_PI",
                "domain": "triangle",
                "dimension": 2,
                "degree": 1,
                "points": 1,
                "quality": "PI",
                "nodes": [[0.3333333333333333, 0.3333333333333333, 0.5]],
            }
            text2 = json.dumps(raw_obj, indent=2) + "\n"
            sha2 = content_sha(text2)
            p2.write_text(text2, encoding="utf8")
            self.assertTrue(ppr.finalize_rule_metadata(str(p2)))
            updated2 = p2.read_text(encoding="utf8")
            self.assertEqual(content_sha(updated2), sha2)
            parsed2 = json.loads(updated2)
            self.assertEqual(parsed2["symmetry"], "full")
            self.assertEqual(parsed2["status"], "proven")

    def test_is_proven_and_ready_checks_proof_sha_status_and_symmetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            rule_path = Path(tmp) / "CA-C1-01-1-PI-MPC.json"
            proof_path = Path(tmp) / "CA-C1-01-1-PI-MPC.proof"
            rule = {
                "id": "CA-C1-01-1-PI-MPC",
                "family": "minimal_pointcount_for_degree_n_PI",
                "domain": "interval",
                "dimension": 1,
                "degree": 1,
                "points": 1,
                "quality": "PI",
                "status": "proven",
                "nodes": [[0.0]],
                "weights": [2.0],
            }
            text = dumps_rule(rule)
            rule_path.write_text(text, encoding="utf8")
            self.assertFalse(ppr.is_proven_and_ready(str(rule_path)))

            proof = {
                "sha": content_sha(text),
                "ok_stored": True,
                "ok_exist": True,
                "exist": {"quality_proved": "PI"},
            }
            proof_path.write_text(json.dumps(proof), encoding="utf8")
            self.assertTrue(ppr.is_proven_and_ready(str(rule_path)))

            # Wrong proof sha -> not ready
            proof_bad = dict(proof, sha="0000000000000000")
            proof_path.write_text(json.dumps(proof_bad), encoding="utf8")
            self.assertFalse(ppr.is_proven_and_ready(str(rule_path)))

            # Status not proven -> not ready
            proof_path.write_text(json.dumps(proof), encoding="utf8")
            rule_path.write_text(text.replace('"proven"', '"proposed"'), encoding="utf8")
            self.assertFalse(ppr.is_proven_and_ready(str(rule_path)))

    def test_end_to_end_invalid_rule_fails_fast_without_minimizing_or_proving(self):
        # Create a temporary untracked rule file inside rules/ with a bad residual and clean up afterwards.
        rule_path = Path(ROOT) / "rules" / "minimal_pointcount_for_degree_n_PI" / "triangle" / "CA-T2-01-2-PI-MPC-z.json"
        proof_path = rule_path.with_suffix(".proof")
        bad_rule = {
            "id": "CA-T2-01-2-PI-MPC-z",
            "family": "minimal_pointcount_for_degree_n_PI",
            "domain": "triangle",
            "dimension": 2,
            "degree": 1,
            "points": 2,
            "quality": "PI",
            "nodes": [[0.2, 0.2, 0.3], [0.5, 0.3, 0.3]],  # sum of weights = 0.6 != 0.5
        }
        try:
            rule_path.write_text(json.dumps(bad_rule, indent=2) + "\n", encoding="utf8")
            with patch.object(ppr, "minimize_rule_if_applicable", side_effect=AssertionError("should not minimize")), \
                 patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", "--jobs", "1"]):
                rc = ppr.main()
            self.assertNotEqual(rc, 0)
            self.assertFalse(proof_path.exists())
        finally:
            if rule_path.exists():
                rule_path.unlink()
            if proof_path.exists():
                proof_path.unlink()

    def test_end_to_end_valid_proposed_rule_minimizes_proves_and_is_idempotent(self):
        # A valid 2-point degree-1 PI square rule on [-1, 1]^2 (area 4) with unequal weights:
        # w1 = 1.0 at (-0.9, 0.0) [margin 0.1], w2 = 3.0 at (0.3, 0.0) [margin 0.7].
        # Equalising the weights pulls (-0.9, 0) inward so both sum(w^2) and boundary margin improve.
        rule_path = Path(ROOT) / "rules" / "minimal_pointcount_for_degree_n_PI" / "square" / "CA-C2-01-2-PI-MPC-z.json"
        proof_path = rule_path.with_suffix(".proof")
        proposed = {
            "id": "CA-C2-01-2-PI-MPC-z",
            "family": "minimal_pointcount_for_degree_n_PI",
            "domain": "square",
            "dimension": 2,
            "degree": 1,
            "points": 2,
            "quality": "PI",
            "origin": "found",
            "method": "unit test",
            "author": "test",
            "nodes": [[-0.9, 0.0, 1.0], [0.3, 0.0, 3.0]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            changed_list = Path(tmp) / "changed.txt"
            try:
                rule_path.write_text(json.dumps(proposed, indent=2) + "\n", encoding="utf8")
                with patch.object(sys, "argv", [
                    "prepare_pr_rules.py", "--base", "HEAD", "--jobs", "1",
                    "--changed-list", str(changed_list),
                ]):
                    rc = ppr.main()
                self.assertEqual(rc, 0)
                self.assertTrue(proof_path.exists())
                final_data = json.loads(rule_path.read_text(encoding="utf8"))
                self.assertEqual(final_data["status"], "proven")
                self.assertIn("symmetry", final_data)
                # L2 minimisation should have equalised the weights towards [2.0, 2.0].
                weights = [row[-1] for row in final_data["nodes"]]
                self.assertLess(sum(w * w for w in weights), 1.0 ** 2 + 3.0 ** 2)
                self.assertTrue(ppr.is_proven_and_ready(str(rule_path)))
                listed = changed_list.read_text(encoding="utf8").splitlines()
                self.assertIn("rules/minimal_pointcount_for_degree_n_PI/square/CA-C2-01-2-PI-MPC-z.json", listed)
                self.assertIn("rules/minimal_pointcount_for_degree_n_PI/square/CA-C2-01-2-PI-MPC-z.proof", listed)

                # Second run on an already-proven rule must skip minimisation and succeed cleanly.
                with patch.object(ppr, "minimize_rule_if_applicable", side_effect=AssertionError("should not re-minimize")), \
                     patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", "--jobs", "1"]):
                    rc2 = ppr.main()
                self.assertEqual(rc2, 0)
            finally:
                if rule_path.exists():
                    rule_path.unlink()
                if proof_path.exists():
                    proof_path.unlink()

    def test_check_pending_cli_reports_true_until_proof_exists(self):
        import io
        from contextlib import redirect_stdout
        rule_path = Path(ROOT) / "rules" / "minimal_pointcount_for_degree_n_PI" / "interval" / "CA-C1-01-1-PI-MPC-z.json"
        proof_path = rule_path.with_suffix(".proof")
        rule = {
            "id": "CA-C1-01-1-PI-MPC-z",
            "family": "minimal_pointcount_for_degree_n_PI",
            "domain": "interval",
            "dimension": 1,
            "degree": 1,
            "points": 1,
            "quality": "PI",
            "status": "proven",
            "nodes": [[0.0]],
            "weights": [2.0],
        }
        try:
            text = dumps_rule(rule)
            rule_path.write_text(text, encoding="utf8")
            buf = io.StringIO()
            with redirect_stdout(buf), patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", "--check-pending"]):
                self.assertEqual(ppr.main(), 0)
            self.assertEqual(buf.getvalue().strip(), "pending=true")

            proof = {
                "sha": content_sha(text),
                "ok_stored": True,
                "ok_exist": True,
                "exist": {"quality_proved": "PI"},
            }
            proof_path.write_text(json.dumps(proof), encoding="utf8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2), patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", "--check-pending"]):
                self.assertEqual(ppr.main(), 0)
            self.assertEqual(buf2.getvalue().strip(), "pending=false")
        finally:
            if rule_path.exists():
                rule_path.unlink()
            if proof_path.exists():
                proof_path.unlink()


if __name__ == "__main__":
    unittest.main()
