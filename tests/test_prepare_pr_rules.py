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
    def isolated_repo(self):
        """A real, clean Git repository with the actual preparation programs.

        Keep subprocesses on the small fixture too; using the live catalog
        makes each changed-rule check scan the complete collection, and a
        developer's unrelated uncommitted rules must not become test inputs.
        """
        import shutil
        import subprocess
        import rule_paths

        repo = Path(self.enterContext(tempfile.TemporaryDirectory())) / "repo"
        repo.mkdir()
        for directory in ("tools", "code", "content", "i18n"):
            shutil.copytree(Path(ROOT) / directory, repo / directory,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbc", "*.nbi"))
        # Three genuine family definitions, one already-published literature
        # rule and its matching proof. The latter must stay byte-for-byte
        # unchanged; all new rule files are created by the tests below.
        files = (
            "rules/atlas/asym/PI/family.json",
            "rules/atlas/asym/equal_weights/family.json",
            "rules/literature/2d/triangle/asym/taylor_2008/family.json",
            "rules/literature/2d/triangle/asym/taylor_2008/CA-T2-10-24-PI-TA.json",
            "rules/literature/2d/triangle/asym/taylor_2008/CA-T2-10-24-PI-TA.proof",
        )
        for name in files:
            dest = repo / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(ROOT) / name, dest)
        for domain in ("triangle", "square"):
            (repo / "rules/atlas/asym/PI" / domain).mkdir()
        (repo / "rules/literature/1d/interval/sym/equal_weights_1874").mkdir(parents=True)

        def git(*args):
            subprocess.run(["git", "-c", "user.name=Atlas test", "-c", "user.email=atlas-test@example.invalid",
                            "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.git/no-hooks", *args],
                           cwd=repo, check=True, capture_output=True, text=True)

        git("init", "--quiet", "--template=")
        git("add", "rules")
        git("commit", "--quiet", "-m", "Published baseline")
        self.enterContext(patch.multiple(ppr, ROOT=str(repo), TOOLS=str(repo / "tools")))
        self.enterContext(patch.object(rule_paths, "REPO_RULES", repo / "rules"))
        return repo

    def test_interpolation_rule_paths_are_canonical(self):
        path = "rules/literature/2d/square/interpolation/gimbutas_2020/CA-C2-04-6-PI-GI20.json"
        self.assertEqual(ppr.canonical_rule_path(path), path)
        self.assertTrue(ppr.RULE_OR_PROOF_RE.fullmatch(path.replace(".json", ".proof")))
        # Continue rejecting untrusted paths and non-rule files. The sidecar is
        # accepted by the update whitelist, but not as a copied_from rule.
        for invalid in (
            "/" + path,
            path.replace("/interpolation/", "/other/"),
            path.replace("/2d/", "/3d/"),
            path.replace("/interpolation/", "/../interpolation/"),
            path.replace(".json", ".proof"),
            path.rsplit("/", 1)[0] + "/family.json",
            path.replace("gimbutas_2020", ".."),
        ):
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                ppr.canonical_rule_path(invalid)

    def test_metadata_only_proof_reuse_preserves_every_other_field_and_sidecar(self):
        raw = '{"id":"CA-C1-01-1-PI-MPC","domain":"interval","degree":1,"quality":"PI","status":"proven","dimension":1,"points":1,"nodes":[[0.000,2.0]]}\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"CA-C1-01-1-PI-MPC.json"
            proof = json.dumps({"sha":content_sha(raw),"ok_stored":True,"ok_exist":True,
                                "exist":{"quality_proved":"PI"}})
            path.with_suffix(".proof").write_text(proof)
            def base_file(_base,name):
                return proof if name.endswith(".proof") else raw
            new = raw.rstrip()[:-1]+',"interpolation":{"degree":0,"condition":1.0}}\n'
            path.write_text(new)
            with patch.object(ppr,"base_file",side_effect=base_file):
                self.assertTrue(ppr.unchanged_proven_copy(str(path),new,"rules/test/interval/"+path.name,"HEAD"))
                for wrong in (new.replace("0.000","0.0"),new.replace('"proven"','"proposed"'),new.replace("2.0","1.99")):
                    path.write_text(wrong)
                    self.assertFalse(ppr.unchanged_proven_copy(str(path),wrong,"rules/test/interval/"+path.name,"HEAD"))
                path.write_text(new)
                path.with_suffix(".proof").write_text(proof+"\n")
                self.assertFalse(ppr.unchanged_proven_copy(str(path),new,"rules/test/interval/"+path.name,"HEAD"))

    def test_embedding_backfill_preserves_historical_copy_after_source_replay_change(self):
        # The target is already on trusted main. Its source later acquired a
        # different reproduction command, which is not an edit to this copy.
        source_path = "rules/atlas/asym/PI/disk/CA-B2-03-1-PI-MPC.json"
        target_path = "rules/atlas/sym/PI/disk/CA-B2-03-1-PI-MSYM.json"
        upper = dict(id="CA-B2-03-1-PI-MPC",domain="disk",degree=3,quality="PI",
                     family="minimal_pointcount_for_degree_n_PI",status="proven",dimension=2,
                     points=1,nodes=[[0.0,0.0,3.141592653589793]],method="source method",
                     reproduce=dict(command="new command"))
        source = json.dumps(upper)
        target = dict(upper,id="CA-B2-03-1-PI-MSYM",family="minimal_fully_symmetric",
                      copied_from=source_path,method="copy; source method",reproduce=dict(command="old command"))
        prior = json.dumps(target)
        proof = json.dumps(dict(sha=content_sha(prior),ok_stored=True,ok_exist=True,exist=dict(quality_proved="PI")))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/target_path
            path.parent.mkdir(parents=True)
            path.with_suffix(".proof").write_text(proof)
            path.write_text(json.dumps(dict(target,embedding=dict(status="no_reduction",degree=1,points=1))))
            bindings = {source_path:source,target_path:prior,
                        source_path[:-5]+".proof":proof,target_path[:-5]+".proof":proof}
            with patch.object(ppr,"ROOT",tmp), patch.object(ppr,"base_file",side_effect=lambda _base,name:bindings[name]):
                self.assertTrue(ppr.validate_copied_rule(str(path),"HEAD"))
                # A changed provenance or numeric token is not metadata-only;
                # the ordinary source command check must still reject it.
                path.write_text(json.dumps(dict(target,reproduce=dict(command="incorrect command"))))
                with self.assertRaisesRegex(ValueError,"source reproduction command"):
                    ppr.validate_copied_rule(str(path),"HEAD")
                path.write_text(json.dumps(dict(target,embedding=dict(status="no_reduction",degree=1,points=1))))
                path.with_suffix(".proof").write_text(proof+"\n")
                with self.assertRaisesRegex(ValueError,"source reproduction command"):
                    ppr.validate_copied_rule(str(path),"HEAD")

    def test_metadata_only_main_retains_trusted_proof_without_reverification(self):
        raw = '{"id":"CA-C1-01-1-PI-MPC","domain":"interval","degree":1,"quality":"PI","status":"proven","dimension":1,"points":1,"nodes":[[0.000,2.0]]}\n'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"CA-C1-01-1-PI-MPC.json"
            proof = json.dumps({"sha":content_sha(raw),"ok_stored":True,"ok_exist":True,
                                "exist":{"quality_proved":"PI"}})
            path.with_suffix(".proof").write_text(proof)
            path.write_text(raw.rstrip()[:-1]+',"interpolation":{"degree":0,"condition":1.0}}\n')
            report=Path(tmp)/"report.json"
            with patch.object(ppr,"ROOT",tmp), \
                 patch.object(ppr,"changed_rule_files",return_value=[str(path)]), \
                 patch.object(ppr,"validate_copied_rule",return_value=False), \
                 patch.object(ppr,"base_file",side_effect=lambda _base,name:proof if name.endswith(".proof") else raw), \
                 patch.object(ppr,"run_step",return_value=0) as runner, \
                 patch.object(sys,"argv",["prepare_pr_rules.py","--base","HEAD","--report",str(report)]):
                self.assertEqual(ppr.main(),0)
                self.assertEqual(runner.call_count,1)
                self.assertIn("build_atlas.py",runner.call_args.args[0][1])
            self.assertEqual(path.with_suffix(".proof").read_text(),proof)
            self.assertEqual(json.loads(report.read_text())["reused_metadata_only"],[path.name])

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
        self.assertFalse(ppr.should_minimize("own", "square", "PI", family="embedded"))
        self.assertTrue(ppr.should_minimize("own", "square", "PI", family="minimal_fully_symmetric"))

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

    def test_single_parse_proof_status_binds_exact_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"CA-C1-01-1-PI-MPC.json"
            raw='{"id":"CA-C1-01-1-PI-MPC","family":"test","domain":"interval","dimension":1,"degree":1,"quality":"PI","status":"proven","nodes":[[-0.0,2.0000000000000000]]}'
            path.write_text(raw)
            proof={"sha":content_sha(raw),"ok_stored":True,"ok_exist":True,
                   "exist":{"quality_proved":"PI"}}
            path.with_suffix(".proof").write_text(json.dumps(proof))
            metadata,valid=ppr.read_rule_proof_status(path)
            self.assertTrue(valid)
            self.assertEqual(metadata["family"],"test")
            self.assertTrue(ppr.has_matching_proof(path))
            # Equal binary64 numbers with different textual tokens must not share a proof.
            path.write_text(raw.replace("2.0000000000000000","2.0"))
            self.assertFalse(ppr.has_matching_proof(path))
            path.write_text(raw)
            for field in ("ok_stored","ok_exist"):
                path.with_suffix(".proof").write_text(json.dumps(dict(proof,**{field:False})))
                self.assertFalse(ppr.has_matching_proof(path))
            path.with_suffix(".proof").write_text(json.dumps(proof))
            path.write_text(raw.replace('[-0.0,2.0000000000000000]','[-0.0]'))
            self.assertFalse(ppr.has_matching_proof(path))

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
        # Create an untracked rule with a bad residual in the isolated repository.
        repo = self.isolated_repo()
        rule_path = repo / "rules/atlas/asym/PI" / "triangle" / "CA-T2-01-2-PI-MPC-z.json"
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
        repo = self.isolated_repo()
        rule_path = repo / "rules/atlas/asym/PI" / "square" / "CA-C2-01-2-PI-MPC-z.json"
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
                self.assertIn("rules/atlas/asym/PI/square/CA-C2-01-2-PI-MPC-z.json", listed)
                self.assertIn("rules/atlas/asym/PI/square/CA-C2-01-2-PI-MPC-z.proof", listed)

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

    def test_new_literature_is_prepared_without_changing_source_values(self):
        # Ephemeral test fixture, never an actual published rule.
        repo = self.isolated_repo()
        path = repo / "rules/literature/2d/triangle/asym/taylor_2008/CA-T2-01-1-PI-TA-z.json"
        sidecar = path.with_suffix(".proof")
        raw = ('{"id":"CA-T2-01-1-PI-TA-z","family":"taylor_2008",'
               '"domain":"triangle","dimension":2,"degree":1,"points":1,"quality":"PI",'
               '"status":"proposed","origin":"literature","source":"test fixture only",'
               '"author":"test","method":"unmodified test data",'
               '"nodes":[[0.3333333333333333333333,0.3333333333333333333333,0.5000]]}\n')
        with tempfile.TemporaryDirectory() as tmp:
            changed_list = Path(tmp) / "changed.txt"
            try:
                path.write_text(raw, encoding="utf8")
                self.assertTrue(ppr.is_new_literature(str(path), "HEAD"))
                existing = path.parent / "CA-T2-10-24-PI-TA.json"
                self.assertFalse(ppr.is_new_literature(str(existing), "HEAD"))
                original = existing.read_bytes()
                original_proof = existing.with_suffix(".proof").read_bytes()
                self.assertFalse(ppr.finalize_rule_metadata(str(existing)))
                self.assertEqual(existing.read_bytes(), original)
                with patch.object(ppr, "minimize_rule_if_applicable", side_effect=AssertionError("no literature minimisation")), \
                     patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", "--jobs", "1", "--changed-list", str(changed_list)]):
                    self.assertEqual(ppr.main(), 0)
                self.assertTrue(ppr.is_proven_and_ready(str(path)))
                final = path.read_text(encoding="utf8")
                self.assertEqual(ppr.exact_rule_core(raw), ppr.exact_rule_core(final))
                self.assertEqual(content_sha(raw), content_sha(final))
                before, after = json.loads(raw), json.loads(final)
                before.pop("status")
                self.assertEqual(after.pop("status"), "proven")
                self.assertEqual(after.pop("symmetry"), "full")
                self.assertEqual(after.pop("interpolation"), {"degree": 0, "condition": 1.0})
                self.assertEqual(after.pop("embedding"), {"status": "not_applicable"})
                self.assertEqual(before, after)
                self.assertEqual(set(changed_list.read_text().splitlines()),
                                 {path.relative_to(repo).as_posix(), sidecar.relative_to(repo).as_posix()})
                self.assertNotIn(path.relative_to(repo).as_posix(), ppr.working_tree_rule_updates())
                self.assertNotIn(sidecar.relative_to(repo).as_posix(), ppr.working_tree_rule_updates())
                same_proof = sidecar.read_bytes()
                with patch.object(sys, "argv", ["prepare_pr_rules.py", "--base", "HEAD", "--jobs", "1"]):
                    self.assertEqual(ppr.main(), 0)
                self.assertEqual(sidecar.read_bytes(), same_proof)
                self.assertEqual(existing.read_bytes(), original)
                self.assertEqual(existing.with_suffix(".proof").read_bytes(), original_proof)
            finally:
                path.unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)

    def test_bad_fresh_report_does_not_finalize_literature(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "CA-T2-01-1-PI-TA.json"
            raw = dumps_rule(dict(id=path.stem, family="taylor_2008", domain="triangle", dimension=2,
                                  degree=1, points=1, quality="PI", status="proposed",
                                  nodes=[[1 / 3, 1 / 3]], weights=[0.5]))
            path.write_text(raw, encoding="utf8")
            report = Path(tmp) / "report.json"
            result = dict(id=path.stem, file=str(path), sha=content_sha(raw), ok_stored=True,
                          ok_exist=False, exist={"quality_proved": "PI"})
            report.write_text(json.dumps({"rules": [result]}), encoding="utf8")
            with self.assertRaises(ValueError):
                ppr.prepare_literature_from_report(report, [str(path)])
            self.assertEqual(path.read_text(encoding="utf8"), raw)
            self.assertFalse(path.with_suffix(".proof").exists())

    def test_check_pending_cli_reports_true_until_proof_exists(self):
        import io
        from contextlib import redirect_stdout
        repo = self.isolated_repo()
        rule_path = repo / "rules" / "literature" / "1d" / "interval" / "sym" / "equal_weights_1874" / "CA-C1-01-1-PI-EQW-z.json"
        proof_path = rule_path.with_suffix(".proof")
        rule = {
            "id": "CA-C1-01-1-PI-EQW-z",
            "family": "equal_weights",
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
