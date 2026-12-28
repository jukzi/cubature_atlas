"""Proof routing for trusted exact copies of Gauss product rules."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import gauss_proof
import prepare_pr_rules as ppr
import partition_proof_rules as partitioner
import verify_gauss_rules as vgr
import verify_rigorous
from rule_io import content_sha, dumps_rule


class GaussExactCopyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for mod in (ppr, vgr, verify_rigorous, partitioner):
            change = patch.object(mod, "ROOT", str(self.root))
            change.start()
            self.addCleanup(change.stop)
        self.git("init", "-q")
        self.paths = {}
        for domain, dimension, abbrev in (("interval", 1, "C1"), ("square", 2, "C2")):
            x, w = np.polynomial.legendre.leggauss(2)
            X, W = gauss_proof.product_rule(domain, 2, {a: (x.tolist(), w.tolist()) for a in range(3)})
            s_id = "CA-%s-03-%d-PI-GL" % (abbrev, len(W))
            t_id = "CA-%s-03-%d-PI-MPC" % (abbrev, len(W))
            src = self.root / "rules" / "gauss_legendre" / domain / (s_id + ".json")
            dst = self.root / "rules" / "minimal_pointcount_for_degree_n_PI" / domain / (t_id + ".json")
            src.parent.mkdir(parents=True)
            dst.parent.mkdir(parents=True)
            raw = dumps_rule(dict(id=s_id, family="gauss_legendre", domain=domain,
                                  dimension=dimension, degree=3, points=len(W), quality="PI",
                                  origin="formula", method="Gaussian product", status="proven",
                                  nodes=X, weights=W))
            src.write_text(raw, encoding="utf8")
            source_result = vgr.check_rule(str(src))
            self.assertTrue(source_result["ok_stored"] and source_result["ok_exist"])
            verify_rigorous.save_proof(source_result)
            (src.parent.parent / "family.json").write_text('{"role":"gauss"}', encoding="utf8")
            (dst.parent.parent / "family.json").write_text('{"role":"pi"}', encoding="utf8")
            self.paths[domain] = (src, dst, raw)
        self.git("add", "rules")
        self.commit("base products with fresh proof")
        for src, dst, raw in self.paths.values():
            dst.write_text(ppr.copy_rule_text(raw, src.relative_to(self.root).as_posix(), dst.stem,
                                             dst.parent.parent.name), encoding="utf8")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True,
                              capture_output=True, text=True).stdout

    def commit(self, msg):
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", msg)

    def test_strict_fresh_target_proof_and_exact_finalization_both_domains(self):
        for src, dst, raw in self.paths.values():
            with self.subTest(domain=dst.parent.name):
                old_source_proof = src.with_suffix(".proof").read_bytes()
                before = dst.read_text(encoding="utf8")
                with patch.object(vgr, "gauss_product_proof", wraps=gauss_proof.gauss_product_proof) as proof:
                    out = vgr.check_rule(str(dst), exact_copies_base="HEAD")
                    proof.assert_called_once()
                self.assertEqual(out["id"], dst.stem)
                self.assertEqual(out["file"], dst.relative_to(self.root).as_posix())
                self.assertEqual(out["sha"], content_sha(raw))
                self.assertTrue(out["ok_stored"] and out["ok_exist"])
                self.assertEqual(out["exist"]["quality_proved"], "PI")
                self.assertEqual(out["exist"]["mode"], "gauss-product")
                self.assertEqual(out["status"], "proposed")
                verify_rigorous.save_proof(out)
                ppr.finalize_rule_metadata(str(dst))
                self.assertTrue(ppr.has_matching_proof(str(dst)))
                self.assertEqual(ppr.exact_rule_core(dst.read_text()), ppr.exact_rule_core(before))
                self.assertEqual(src.with_suffix(".proof").read_bytes(), old_source_proof)

    def test_original_mode_rejects_copy_and_copy_mode_rejects_original(self):
        src, dst, _ = self.paths["interval"]
        with self.assertRaisesRegex(ValueError, "not a rule of the family"):
            vgr.check_rule(str(dst))
        with self.assertRaisesRegex(ValueError, "not a validated exact copy"):
            vgr.check_rule(str(src), exact_copies_base="HEAD")

    def test_invalid_source_path_tokens_and_base_proof_rejected_before_math(self):
        src, dst, _ = self.paths["square"]
        raw = dst.read_text()
        with patch.object(vgr, "gauss_product_proof", side_effect=AssertionError("invalid copy")):
            for bad in (raw.replace(src.relative_to(self.root).as_posix(), "../rule.json"),
                        raw.replace('"copied_from":', '"not_copied_from":'),
                        raw.replace("0.5773502691896257", "0.5773502691896258")):
                self.assertNotEqual(bad, raw)
                dst.write_text(bad)
                with self.assertRaises(ValueError):
                    vgr.check_rule(str(dst), exact_copies_base="HEAD")
            dst.write_text(raw)
            proof = src.with_suffix(".proof")
            proof.write_text("{}")
            self.git("add", str(proof))
            self.commit("bad base proof")
            with self.assertRaisesRegex(ValueError, "matching base proof"):
                vgr.check_rule(str(dst), exact_copies_base="HEAD")

    def test_non_gauss_source_cannot_use_route(self):
        src, dst, raw = self.paths["interval"]
        other = self.root / "rules" / "other" / "interval" / (src.stem + ".json")
        other.parent.mkdir(parents=True)
        other_raw = raw.replace('"family": "gauss_legendre"', '"family": "other"')
        other.write_text(other_raw)
        other.with_suffix(".proof").write_bytes(src.with_suffix(".proof").read_bytes())
        self.git("add", str(other), str(other.with_suffix(".proof")))
        self.commit("non-Gauss source")
        new = ppr.copy_rule_text(other_raw, other.relative_to(self.root).as_posix(), dst.stem,
                                 dst.parent.parent.name)
        dst.write_text(new)
        self.assertTrue(ppr.validate_copied_rule(str(dst), "HEAD"))
        with patch.object(vgr, "gauss_product_proof", side_effect=AssertionError("wrong source family")):
            with self.assertRaisesRegex(ValueError, "not a validated exact copy"):
                vgr.check_rule(str(dst), exact_copies_base="HEAD")

    def test_cli_explicit_paths_are_not_silently_discarded(self):
        # Use the actual command-line entry point and worker process in the
        # temporary repository, not a mocked proof result or subprocess.
        tools = self.root / "tools"
        tools.mkdir()
        source_tools = Path(ppr.__file__).parent
        for filename in ("verify_gauss_rules.py", "prepare_pr_rules.py", "gauss_proof.py",
                         "verify_rigorous.py", "pyramid.py", "rule_io.py", "atlas_symmetry.py",
                         "partition_proof_rules.py", "rule_paths.py"):
            shutil.copyfile(source_tools / filename, tools / filename)

        def invoke(*args):
            return subprocess.run([sys.executable, str(tools / "verify_gauss_rules.py"),
                                   "--strict", "--jobs", "1", *args],
                                  cwd=self.root, capture_output=True, text=True, timeout=30)

        src, dst, _ = self.paths["interval"]
        square = self.paths["square"][1]
        bad = invoke(str(dst))
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("not a rule of the family", bad.stderr)
        ok = invoke("--exact-copies-base", "HEAD", "--save", str(dst), str(square))
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("checked 2 Gauss rules: 2 proven", ok.stdout)
        for f in (dst, square):
            result = json.loads(f.with_suffix(".proof").read_text())
            self.assertEqual(result["id"], f.stem)
            self.assertEqual(result["sha"], content_sha(f.read_text()))
        original = invoke(str(src))
        self.assertEqual(original.returncode, 0, original.stderr)
        self.assertIn("checked 1 Gauss rules: 1 proven", original.stdout)
        # Simulate the admitted copies on a trusted manual-run HEAD. The
        # partition CLI must route both to the same actual strict worker.
        for f in (dst, square):
            ppr.finalize_rule_metadata(str(f))
        self.git("add", "rules")
        self.commit("admitted exact copies")
        general_list = self.root / "general.txt"
        copy_list = self.root / "gauss-copies.txt"
        partitioned = subprocess.run(
            [sys.executable, str(tools / "partition_proof_rules.py"), "--base", "HEAD",
             "--general-list", str(general_list), "--copy-list", str(copy_list)],
            input=self.git("ls-files", "rules/*/*/*.json"), cwd=self.root, capture_output=True,
            text=True, timeout=30)
        self.assertEqual(partitioned.returncode, 0, partitioned.stderr)
        self.assertEqual(general_list.read_text(), "")
        copies = copy_list.read_text().splitlines()
        self.assertEqual(set(copies), {f.relative_to(self.root).as_posix() for f in (dst, square)})
        manual = invoke("--exact-copies-base", "HEAD", *copies)
        self.assertEqual(manual.returncode, 0, manual.stderr)
        self.assertIn("checked 2 Gauss rules: 2 proven", manual.stdout)

    def test_full_partition_rejects_bad_gauss_path_and_numbers(self):
        src, dst, _ = self.paths["square"]
        paths = [src.relative_to(self.root).as_posix(), dst.relative_to(self.root).as_posix()]
        self.git("add", str(dst))
        self.assertEqual(partitioner.partition(paths, "HEAD"), ([], paths[1:]))
        raw = dst.read_text()
        for bad in (raw.replace(src.relative_to(self.root).as_posix(), "../rule.json"),
                    raw.replace("0.5773502691896257", "0.5773502691896258")):
            dst.write_text(bad)
            with self.assertRaises(ValueError):
                partitioner.partition(paths, "HEAD")
        # No declaration means an ordinary rule. Literal marker alone is
        # not enough to obtain Gauss dispatch or skip the general proof.
        dst.write_text(raw.replace('"copied_from":', '"not_copied_from":'))
        self.assertEqual(partitioner.partition(paths, "HEAD"), (paths[1:], []))

    def test_partition_keeps_non_gauss_copies_and_ordinary_rules_general(self):
        src, dst, raw = self.paths["interval"]
        other = self.root / "rules" / "other" / "interval" / (src.stem + ".json")
        other.parent.mkdir(parents=True)
        other_raw = raw.replace('"family": "gauss_legendre"', '"family": "other"')
        other.write_text(other_raw)
        other.with_suffix(".proof").write_bytes(src.with_suffix(".proof").read_bytes())
        self.git("add", str(other), str(other.with_suffix(".proof")))
        self.commit("non-Gauss source")
        new = ppr.copy_rule_text(other_raw, other.relative_to(self.root).as_posix(), dst.stem,
                                 dst.parent.parent.name)
        dst.write_text(new)
        self.git("add", str(dst))
        paths = [f.relative_to(self.root).as_posix() for f in (src, other, dst)]
        self.assertEqual(partitioner.partition(paths, "HEAD"), (paths[1:], []))

    def test_prepare_dispatch_and_save_only_for_copy_needing_preparation(self):
        src, dst, _ = self.paths["interval"]
        proved = self.paths["square"][1]
        paths = [str(src), str(dst), str(proved)]
        with patch.object(ppr, "changed_rule_files", return_value=paths), \
             patch.object(ppr, "is_proven_and_ready", side_effect=lambda f: f != str(dst)), \
             patch.object(ppr, "minimize_rule_if_applicable", side_effect=AssertionError("no L2 for copy")), \
             patch.object(ppr, "finalize_rule_metadata") as final, \
             patch.object(ppr, "run_step", return_value=0) as run, \
             patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD"]):
            self.assertEqual(ppr.main(), 0)
        commands = [c.args[0] for c in run.call_args_list]
        self.assertEqual(len(commands), 5)
        self.assertIn("--numerical-only", commands[0])
        self.assertIn(str(src), commands[1])
        self.assertNotIn("--save", commands[1])
        self.assertNotIn("--exact-copies-base", commands[1])
        self.assertIn(str(dst), commands[2])
        self.assertIn("--strict", commands[2])
        self.assertIn("--exact-copies-base", commands[2])
        self.assertIn("--save", commands[2])
        self.assertIn(str(proved), commands[3])
        self.assertNotIn("--save", commands[3])
        final.assert_called_once_with(str(dst))
        self.assertIn("--changed", commands[4])
        self.assertNotIn("--numerical-only", commands[4])


if __name__ == "__main__":
    unittest.main()
