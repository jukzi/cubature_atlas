"""Fail-closed workflow orchestration regression tests (no proof arithmetic)."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import proof_shards as shards


class ProofShards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.root_repo = self.root / "repo"
        self.root_repo.mkdir()
        self.reports = self.root / "reports"
        self.reports.mkdir()
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Test")
        for i in range(7):
            path = self.root_repo / f"rules/demo/tetra/rule-{i}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"id": f"rule-{i}", "domain": "tetra",
                                        "degree": i + 1, "quality": "PI",
                                        "nodes": [[0.2, 0.2, 0.2, 1.0]]}))
            if i != 6:
                path.with_suffix(".proof").write_text(json.dumps({"seconds": 100 - i}))
        self.git("add", ".")
        self.git("commit", "-qm", "initial")
        self.plan = shards.make_plan(self.root_repo, 3)

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root_repo, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def populate_reports(self):
        for shard in self.plan["shards"]:
            report = {"tool": shards.VERIFIER, "rules": []}
            for path in shard["files"]:
                report["rules"].append({"file": path, "sha": shards.file_sha(self.root_repo, path),
                                        "stored": {}, "exist": {},
                                        "ok_stored": True, "ok_exist": False})
            (self.reports / f"report-{shard['id']}.json").write_text(json.dumps(report))

    def change_report(self, change):
        path = self.reports / "report-0.json"
        report = json.loads(path.read_text())
        change(report)
        path.write_text(json.dumps(report))

    def collect(self):
        return shards.collect(self.root_repo, self.plan, self.reports)

    def test_classification_real_git_and_dispatch(self):
        self.assertEqual("normal", shards.classify(self.root_repo, "workflow_dispatch"))
        p = self.root_repo / "README.md"
        p.write_text("normal rule/tool change")
        self.git("add", ".")
        self.git("commit", "-qm", "normal")
        self.assertEqual("normal", shards.classify(self.root_repo, "pull_request"))
        p = self.root_repo / "tools/proof_shards.py"
        p.parent.mkdir()
        p.write_text("# workflow-only change")
        self.git("add", ".")
        self.git("commit", "-qm", "orchestration only")
        self.assertEqual("normal", shards.classify(self.root_repo, "pull_request"))
        for checker in shards.CHECKER_FILES:
            with self.subTest(checker=checker):
                p = self.root_repo / checker
                p.write_text("# checker change")
                self.git("add", ".")
                self.git("commit", "-qm", "checker")
                self.assertEqual("full", shards.classify(self.root_repo, "pull_request"))
        with self.assertRaises(ValueError):
            shards.classify(self.root_repo, "unexpected")
        with patch("proof_shards.subprocess.run", return_value=subprocess.CompletedProcess([], 128)):
            with self.assertRaises(RuntimeError):
                shards.classify(self.root_repo, "pull_request")

    def test_partition_complete_deterministic_nonempty(self):
        paths = shards.inventory(self.root_repo)
        self.assertEqual(7, len(paths))
        self.assertEqual(self.plan, shards.make_plan(self.root_repo, 3))
        more = shards.make_plan(self.root_repo, 24)
        self.assertEqual(7, len(more["shards"]))
        self.assertEqual(paths, sorted(p for s in more["shards"] for p in s["files"]))
        self.assertTrue(all(s["files"] for s in more["shards"]))
        self.assertEqual(120., shards.estimate(self.root_repo, paths[-1]))
        with self.assertRaises(ValueError):
            shards.partition({}, 24)

    def test_invalid_plan_checkout_gap_overlap_or_empty(self):
        for mutation in (
            lambda p: p.update(head="wrong"),
            lambda p: p["shards"][0]["files"].pop(),
            lambda p: p["shards"][0]["files"].append(p["shards"][1]["files"][0]),
            lambda p: p["shards"][0].update(files=[]),
            lambda p: p["shards"][0].update(id=3),
        ):
            with self.subTest(mutation=mutation):
                plan = copy.deepcopy(self.plan)
                mutation(plan)
                with self.assertRaises(ValueError):
                    shards.validate_plan(self.root_repo, plan)

    def test_run_same_full_flags_and_no_fallback(self):
        with patch("proof_shards.git_head", return_value=self.plan["head"]), \
                patch("proof_shards.subprocess.run") as run:
            report = self.root / "report.json"
            summary = self.root / "summary.md"
            shards.run_shard(self.root_repo, self.plan, 0, report, summary)
            args = run.call_args.args[0]
            self.assertEqual([sys.executable, shards.VERIFIER, "--jobs", "0", "--fail-fast",
                              "--report", str(report), "--summary", str(summary)],
                             args[:9])
            self.assertEqual(self.plan["shards"][0]["files"], args[9:])
            self.assertTrue(run.call_args.kwargs["check"])
            with self.assertRaises(ValueError):
                shards.run_shard(self.root_repo, self.plan, -1, report, summary)

    def test_complete_report_keeps_non_strict_existence_semantics(self):
        self.populate_reports()
        report = self.collect()
        self.assertEqual(shards.VERIFIER, report["tool"])
        self.assertEqual(shards.inventory(self.root_repo),
                         [r["file"] for r in report["rules"]])
        self.assertTrue(all(r["ok_stored"] and not r["ok_exist"] for r in report["rules"]))

    def test_complete_report_preserves_smallest_first_order(self):
        # Degree/path order differs from the current verifier's point-count order.
        for i, path in enumerate(shards.inventory(self.root_repo)):
            src = self.root_repo / path
            dst = src.with_name(f"CA-T3-{i + 1:02d}-{7 - i}-PI-test.json")
            src.rename(dst)
            if src.with_suffix(".proof").exists():
                src.with_suffix(".proof").rename(dst.with_suffix(".proof"))
        self.plan = shards.make_plan(self.root_repo, 3)
        self.populate_reports()
        paths = shards.inventory(self.root_repo)
        self.assertNotEqual(paths, shards.smallest_first(paths))
        self.assertEqual(shards.smallest_first(paths),
                         [row["file"] for row in self.collect()["rules"]])

    def test_verifier_failure_propagates(self):
        with patch("proof_shards.git_head", return_value=self.plan["head"]), \
                patch("proof_shards.subprocess.run", side_effect=subprocess.CalledProcessError(1, "verifier")):
            with self.assertRaises(subprocess.CalledProcessError):
                shards.run_shard(self.root_repo, self.plan, 0, self.root / "report.json", self.root / "summary.md")

    def test_missing_or_extra_report(self):
        self.populate_reports()
        (self.reports / "report-0.json").unlink()
        with self.assertRaises(ValueError):
            self.collect()
        self.populate_reports()
        (self.reports / "report-extra.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.collect()

    def test_malformed_missing_duplicate_wrong_sha_and_bad_verdict(self):
        for mutation in (
            lambda r: r.update(tool="not-the-verifier"),
            lambda r: r.update(rules={}),
            lambda r: r["rules"].pop(),
            lambda r: r["rules"].append(r["rules"][0]),
            lambda r: r["rules"][0].update(sha="wrong"),
            lambda r: r["rules"][0].update(ok_stored=False),
            lambda r: r["rules"][0].update(ok_stored=1),
            lambda r: r["rules"][0].update(ok_exist="true"),
            lambda r: r["rules"][0].update(stored=None),
        ):
            with self.subTest(mutation=mutation):
                self.populate_reports()
                self.change_report(mutation)
                with self.assertRaises(ValueError):
                    self.collect()

    def test_changed_rule_content_rejected(self):
        self.populate_reports()
        path = self.root_repo / shards.inventory(self.root_repo)[0]
        rule = json.loads(path.read_text())
        rule["nodes"][0][0] = 0.21
        path.write_text(json.dumps(rule))
        with self.assertRaises(ValueError):
            self.collect()

    def test_gate_requires_successful_required_branch_and_update_output(self):
        self.assertEqual("true", shards.gate("normal", "success", "success", "skipped",
                                            "true", "pull_request"))
        self.assertEqual("false", shards.gate("normal", "success", "success", "skipped",
                                              "", "workflow_dispatch"))
        self.assertEqual("false", shards.gate("full", "success", "skipped", "success",
                                              "", "pull_request"))
        failures = [
            ("full", "cancelled", "skipped", "success", "", "pull_request"),
            ("full", "failure", "skipped", "success", "", "pull_request"),
            ("full", "success", "skipped", "failure", "", "pull_request"),
            ("full", "success", "skipped", "cancelled", "", "pull_request"),
            ("full", "success", "skipped", "skipped", "", "pull_request"),
            ("full", "success", "success", "success", "", "pull_request"),
            ("normal", "success", "failure", "skipped", "false", "pull_request"),
            ("normal", "success", "cancelled", "skipped", "false", "pull_request"),
            ("normal", "success", "skipped", "skipped", "false", "pull_request"),
            ("normal", "success", "success", "skipped", "", "pull_request"),
            ("normal", "success", "success", "success", "true", "pull_request"),
            ("normal", "success", "success", "skipped", "true", "workflow_dispatch"),
            ("", "success", "success", "skipped", "", "pull_request"),
        ]
        for args in failures:
            with self.subTest(args=args), self.assertRaises(ValueError):
                shards.gate(*args)

    def test_workflow_preserves_required_check_and_artifact_names(self):
        text = (ROOT / ".github/workflows/rigorous.yml").read_text()
        self.assertIn("\n  proofs:\n    needs: [plan, normal-proofs, full-proofs]\n    if: always()", text)
        self.assertEqual(2, text.count("\n          name: interval-proofs"))
        self.assertEqual(2, text.count("\n          name: pr-updates"))
        self.assertEqual(2, text.count("\n          name: interval-report"))
        self.assertIn("python tools/prepare_pr_rules.py", text)
        self.assertIn("\n      fail-fast: true\n      max-parallel: 12\n", text)
        self.assertIn("--jobs 0 --report interval_proofs.json --update --read-only-literature", text)
        self.assertEqual(2, text.count("    needs: proofs\n"))


if __name__ == "__main__":
    unittest.main()
