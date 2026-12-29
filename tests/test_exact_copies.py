"""Tests for preserving already-proven source rules during CI preparation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import prepare_pr_rules as ppr
from rule_io import content_sha


class ExactCopyTests(unittest.TestCase):
    source = "rules/published/square/CA-C2-01-2-PI-LIT.json"
    target = "rules/atlas/asym/PI/square/CA-C2-01-2-PI-MPC.json"
    # The long decimal token deliberately exceeds binary64 precision.
    source_raw = """{
 "id": "CA-C2-01-2-PI-LIT",
 "family": "published",
 "domain": "square",
 "dimension": 2,
 "degree": 1,
 "points": 2,
 "quality": "PI",
 "symmetry": "axes",
 "origin": "literature",
 "source": "Example journal, Table 2",
 "reference": 42,
 "license": "Original publication terms",
 "author": "Original Author",
 "method": "Published coordinates",
 "reproduce": {"script": "code/original.py", "seed": 12, "command": "python code/original.py"},
 "status": "proven",
 "nodes": [
  [-0.90000000000000000000001, 0.0, 1.0],
  [0.30000000000000000000001, 0.0, 3.0]
 ]
}
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source_file = self.root / self.source
        self.source_file.parent.mkdir(parents=True)
        self.source_file.write_text(self.source_raw, encoding="utf8")
        self.target_file = self.root / self.target
        self.target_file.parent.mkdir(parents=True)
        (self.target_file.parent.parent / "family.json").write_text('{"role": "pi"}', encoding="utf8")
        self.proof_file = self.source_file.with_suffix(".proof")
        self.proof = {
            "sha": content_sha(self.source_raw), "ok_stored": True, "ok_exist": True,
            "exist": {"quality_proved": "PI"},
        }
        self.proof_file.write_text(json.dumps(self.proof), encoding="utf8")
        self.git("init", "-q")
        self.git("add", "rules")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
        self.root_patch = patch.object(ppr, "ROOT", str(self.root))
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.copy = ppr.copy_rule_text(self.source_raw, self.source,
                                       self.target_file.stem, self.target_file.parent.parent.name)
        self.target_file.write_text(self.copy, encoding="utf8")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True,
                              capture_output=True, text=True).stdout

    def change_target(self, key, value):
        # Edit a metadata field without reserializing coordinates as floats.
        old = json.loads(self.copy)[key]
        s = self.copy.replace(json.dumps(key) + ": " + json.dumps(old),
                              json.dumps(key) + ": " + json.dumps(value), 1)
        self.target_file.write_text(s, encoding="utf8")

    def test_exact_copy_preserves_provenance_and_numbers(self):
        self.assertTrue(ppr.validate_copied_rule(str(self.target_file), "HEAD"))
        self.assertEqual(content_sha(self.copy), content_sha(self.source_raw))
        self.assertIn("-0.90000000000000000000001", self.copy)
        data = json.loads(self.copy)
        original = json.loads(self.source_raw)
        for key in ("origin", "author", "source", "reference", "license", "reproduce"):
            self.assertEqual(data[key], original[key])
        self.assertTrue(data["method"].endswith(original["method"]))
        self.assertEqual(data["copied_from"], self.source)
        self.assertEqual(data["status"], "proposed")
        with patch.object(ppr, "should_minimize", side_effect=AssertionError("copy must not minimise")):
            self.assertFalse(ppr.minimize_rule_if_applicable(str(self.target_file), base="HEAD"))
        self.assertEqual(self.target_file.read_text(encoding="utf8"), self.copy)

    def test_changed_token_even_with_same_float_rejected(self):
        self.target_file.write_text(self.copy.replace("0.90000000000000000000001",
                                                      "0.90000000000000000000002"), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "exact nodes/weights"):
            ppr.validate_copied_rule(str(self.target_file), "HEAD")

    def test_quality_and_provenance_changes_rejected(self):
        for key, value in (("quality", "PO"), ("origin", "found"),
                           ("source", "Unrelated citation"), ("reference", 43),
                           ("license", "CC BY"), ("author", "Other"), ("method", "New fit")):
            with self.subTest(key=key):
                self.change_target(key, value)
                with self.assertRaises(ValueError):
                    ppr.validate_copied_rule(str(self.target_file), "HEAD")

    def test_invalid_paths_rejected(self):
        for bad in ("../outside.json", "/tmp/rule.json", "rules/../square/CA-1.json",
                    "rules/published/./CA-1.json", "rules/published/square/CA-1.proof",
                    "rules/published/square/family.json", self.target, None):
            with self.subTest(path=bad):
                self.change_target("copied_from", bad)
                with self.assertRaises(ValueError):
                    ppr.validate_copied_rule(str(self.target_file), "HEAD")

    def test_copy_of_retired_family_with_missing_source_is_an_ordinary_rule(self):
        for family in ppr.RETIRED_SOURCE_FAMILIES:
            with self.subTest(family=family):
                self.change_target("copied_from", "rules/%s/square/CA-C2-01-2-PI-OLD.json" % family)
                self.assertFalse(ppr.validate_copied_rule(str(self.target_file), "HEAD"))
                with patch.object(ppr, "should_minimize", return_value=False) as should:
                    self.assertFalse(ppr.minimize_rule_if_applicable(str(self.target_file), base="HEAD"))
                should.assert_called_once()

    def test_missing_source_of_current_family_is_still_an_error(self):
        self.change_target("copied_from", "rules/published/square/CA-C2-09-9-PI-LIT.json")
        with self.assertRaises(subprocess.CalledProcessError):
            ppr.validate_copied_rule(str(self.target_file), "HEAD")

    def test_retired_source_present_but_unproved_or_invalid_base_is_not_absent(self):
        retired = "rules/polyquad_wv/square/CA-C2-01-2-PI-OLD.json"
        path = self.root / retired
        path.parent.mkdir(parents=True)
        path.write_text(self.source_raw, encoding="utf8")
        self.git("add", retired)
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "source without proof")
        self.change_target("copied_from", retired)
        with self.assertRaises(subprocess.CalledProcessError):
            ppr.validate_copied_rule(str(self.target_file), "HEAD")
        self.change_target("copied_from", "rules/fully_symmetric/square/CA-C2-01-2-PI-OLD.json")
        with self.assertRaises(subprocess.CalledProcessError):
            ppr.validate_copied_rule(str(self.target_file), "missing-revision")

    def test_prepare_retired_copy_as_ordinary_with_strict_proof(self):
        path = str(self.target_file)
        self.change_target("copied_from", "rules/fully_symmetric/square/CA-C2-01-2-PI-OLD.json")
        with patch.object(ppr, "changed_rule_files", return_value=[path]), \
             patch.object(ppr, "is_proven_and_ready", return_value=False), \
             patch.object(ppr, "minimize_rule_if_applicable", return_value=False) as minimize, \
             patch.object(ppr, "finalize_rule_metadata"), \
             patch.object(ppr, "run_step", return_value=0) as run, \
             patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD"]):
            self.assertEqual(ppr.main(), 0)
        minimize.assert_called_once_with(path, time_limit=None, base="HEAD")
        strict = [call.args[0] for call in run.call_args_list if "--strict" in call.args[0]]
        self.assertEqual(len(strict), 1)
        self.assertIn(path, strict[0])
        self.assertIn("--update", strict[0])
        self.assertIn("copied_from", json.loads(self.target_file.read_text(encoding="utf8")))

    def test_existing_retired_copy_can_still_use_metadata_only_path(self):
        retired = "rules/polyquad_wv/square/CA-C2-01-2-PI-OLD.json"
        self.change_target("copied_from", retired)
        admitted = self.target_file.read_text(encoding="utf8").replace('"status": "proposed"', '"status": "proven"')
        self.target_file.write_text(admitted, encoding="utf8")
        sidecar = self.target_file.with_suffix(".proof")
        sidecar.write_text(json.dumps(self.proof), encoding="utf8")
        self.git("add", str(self.target_file), str(sidecar))
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "admitted retired copy")
        self.target_file.write_text(admitted.replace('"status": "proven"', '"interpolation": {"degree": 1, "condition": 2.0},\n "status": "proven"'), encoding="utf8")
        self.assertTrue(ppr.validate_copied_rule(str(self.target_file), "HEAD"))

    def test_base_source_and_proof_not_worktree(self):
        # The PR cannot supply a different source (or repair a bad base proof).
        self.source_file.write_text("{}", encoding="utf8")
        self.proof_file.write_text("{}", encoding="utf8")
        self.assertTrue(ppr.validate_copied_rule(str(self.target_file), "HEAD"))
        self.git("add", str(self.proof_file))
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "bad proof")
        self.proof_file.write_text(json.dumps(self.proof), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "matching base proof"):
            ppr.validate_copied_rule(str(self.target_file), "HEAD")

    def test_uncommitted_source_rejected_and_normal_rule_not_copy(self):
        new = self.source.replace("CA-C2-01-2-PI-LIT", "CA-C2-01-2-PI-LIT-a")
        (self.root / new).write_text(self.source_raw, encoding="utf8")
        self.change_target("copied_from", new)
        with self.assertRaises(subprocess.CalledProcessError):
            ppr.validate_copied_rule(str(self.target_file), "HEAD")
        # No declaration means normal CI; no base proof lookup is attempted.
        plain = json.loads(self.copy)
        del plain["copied_from"]
        self.target_file.write_text(json.dumps(plain), encoding="utf8")
        self.assertFalse(ppr.validate_copied_rule(str(self.target_file), "HEAD"))

    def test_retired_source_allows_only_interpolation_metadata_on_proven_copy(self):
        proven = self.copy.replace('"status": "proposed"', '"status": "proven"')
        self.target_file.write_text(proven, encoding="utf8")
        sidecar = self.target_file.with_suffix(".proof")
        sidecar.write_text(json.dumps(self.proof), encoding="utf8")
        self.git("add", str(self.target_file), str(sidecar))
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "admitted copy")
        self.git("rm", str(self.source_file), str(self.proof_file))
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "retired source")

        annotated = proven.replace('"status": "proven"', '"interpolation": {"degree": 1, "condition": 2.0},\n "status": "proven"')
        self.target_file.write_text(annotated, encoding="utf8")
        self.assertTrue(ppr.validate_copied_rule(str(self.target_file), "HEAD"))
        with patch.object(ppr, "changed_rule_files", return_value=[str(self.target_file)]), \
             patch.object(ppr, "is_proven_and_ready", return_value=True), \
             patch.object(ppr, "run_step", return_value=0) as run, \
             patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD"]):
            self.assertEqual(ppr.main(), 0)
        # Only interpolation metadata changed. The identical strict proof
        # already admitted on main is retained, and numerical checks still run.
        self.assertFalse(any("--strict" in call.args[0] for call in run.call_args_list))
        self.assertTrue(any("--numerical-only" in call.args[0] for call in run.call_args_list))
        for bad in (
            annotated.replace("0.90000000000000000000001", "0.90000000000000000000002"),
            annotated.replace("Original Author", "Other Author"),
            annotated.replace('"reference": 42', '"reference": "42"'),
            annotated.replace('"status": "proven"', '"status": "proposed"'),
        ):
            self.target_file.write_text(bad, encoding="utf8")
            with self.assertRaises(subprocess.CalledProcessError):
                ppr.validate_copied_rule(str(self.target_file), "HEAD")
        self.target_file.write_text(annotated, encoding="utf8")
        sidecar.write_text(json.dumps(self.proof) + "\n", encoding="utf8")
        with self.assertRaises(subprocess.CalledProcessError):
            ppr.validate_copied_rule(str(self.target_file), "HEAD")

    def test_prepare_skips_copy_minimisation_but_runs_checks(self):
        path = str(self.target_file)
        with patch.object(ppr, "changed_rule_files", return_value=[path]), \
             patch.object(ppr, "is_proven_and_ready", return_value=False), \
             patch.object(ppr, "minimize_rule_if_applicable", side_effect=AssertionError("no L2 for copy")), \
             patch.object(ppr, "finalize_rule_metadata") as final, \
             patch.object(ppr, "run_step", return_value=0) as run, \
             patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD"]):
            self.assertEqual(ppr.main(), 0)
        self.assertEqual(self.target_file.read_text(encoding="utf8"), self.copy)
        final.assert_called_once_with(path)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 3)
        self.assertIn("--numerical-only", commands[0])
        self.assertIn("--strict", commands[1])
        self.assertIn("--update", commands[1])
        self.assertIn(path, commands[1])
        self.assertIn("--changed", commands[2])
        self.assertNotIn("--numerical-only", commands[2])

    def test_prepare_invalid_copy_fails_before_checks_even_pending(self):
        self.change_target("origin", "found")
        for extra in ([], ["--check-pending"]):
            with patch.object(ppr, "changed_rule_files", return_value=[str(self.target_file)]), \
                 patch.object(ppr, "run_step", side_effect=AssertionError("must fail before checks")), \
                 patch.object(ppr, "minimize_rule_if_applicable", side_effect=AssertionError("must fail before L2")), \
                 patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", *extra]):
                self.assertEqual(ppr.main(), 1)


if __name__ == "__main__":
    unittest.main()
