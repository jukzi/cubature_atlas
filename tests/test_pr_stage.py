"""The lightweight CI gate must never defer mixed or proof-ready snapshots."""
import json
from contextlib import chdir
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pr_stage


class PRStageTests(unittest.TestCase):
    ledger = "rules/atlas/sym/equal_weights/square/search.jsonl"
    rule = "rules/atlas/sym/equal_weights/square/CA-C2-05-12-PI-SEQW.json"
    proof = rule[:-5] + ".proof"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "CI test")
        self.git("config", "user.email", "test@example.invalid")
        self.write(self.ledger, "")
        self.write(self.ledger.rsplit("/", 1)[0] + "/search.py", "# wrapper\n")
        self.write("README.md", "base")
        self.commit()
        self.base = self.git("rev-parse", "HEAD").decode().strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root)

    def write(self, name, text):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf8")

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "snapshot")

    def classify(self):
        self.commit()
        with chdir(self.root):
            return pr_stage.classify(self.base)

    def row(self, status="requested", result=None):
        r = dict(degree=5, max_points=16, seed=3, seconds=100, status=status)
        if status == "searched":
            r.update(result=result or [], run_id=123)
        self.write(self.ledger, json.dumps(r) + "\n")

    def test_pending_request(self):
        self.row()
        self.assertEqual(self.classify(), "search_pending")

    def require_search_complete(self):
        self.commit()
        return subprocess.run(
            [sys.executable, str(Path(pr_stage.__file__).resolve()), "--base", self.base,
             "--require-search-complete"],
            cwd=self.root, capture_output=True, text=True,
        )

    def test_merge_check_blocks_requested_ledger(self):
        self.row()
        result = self.require_search_complete()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(self.ledger + ": degree 5", result.stdout)

    def test_merge_check_blocks_mixed_requested_ledger(self):
        self.row()
        self.write("README.md", "changed")
        result = self.require_search_complete()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("degree 5", result.stdout)

    def test_merge_check_accepts_completed_miss(self):
        self.row("searched")
        self.assertEqual(self.require_search_complete().returncode, 0)

    def test_merge_check_accepts_completed_result(self):
        self.row("searched", [Path(self.rule).name])
        self.write(self.rule, '{"status":"proposed"}')
        self.assertEqual(self.require_search_complete().returncode, 0)

    def test_merge_check_accepts_unrelated_change(self):
        self.write("README.md", "changed")
        self.assertEqual(self.require_search_complete().returncode, 0)

    def test_partial_request_waits_for_terminal_rows(self):
        self.row()
        self.write(self.rule, '{"status":"proposed"}')
        self.assertEqual(self.classify(), "search_pending")

    def test_completed_miss(self):
        self.row("searched")
        self.assertEqual(self.classify(), "ledger_only")

    def test_completed_found_with_rule_needs_proof(self):
        self.row("searched", [Path(self.rule).name])
        self.write(self.rule, '{"status":"proposed"}')
        self.assertEqual(self.classify(), "rule_pending")

    def test_completed_found_with_proof_runs_normal(self):
        self.row("searched", [Path(self.rule).name])
        self.write(self.rule, '{"status":"proven"}')
        self.write(self.proof, '{}')
        self.assertEqual(self.classify(), "normal")

    def test_rule_only_proposal(self):
        self.write(self.rule, '{"status":"proposed"}')
        self.assertEqual(self.classify(), "rule_pending")

    def test_mixed_code_never_deferred(self):
        self.row()
        self.write("README.md", "changed")
        self.assertEqual(self.classify(), "normal")

    def test_ordinary_final_rule_never_deferred(self):
        self.write(self.rule, '{"status":"proven"}')
        self.write(self.proof, '{}')
        self.assertEqual(self.classify(), "normal")

    def test_malformed_ledger_fails(self):
        self.write(self.ledger, '{"status":"requested"}\n')
        with self.assertRaises(ValueError):
            self.classify()

    def test_completed_nonempty_claim_without_rule_not_skipped(self):
        self.row("searched", [Path(self.rule).name])
        self.assertEqual(self.classify(), "normal")

    def test_deleted_ledger_fails(self):
        (self.root / self.ledger).unlink()
        with self.assertRaises(ValueError):
            self.classify()

    def test_noncanonical_path_stays_normal(self):
        self.write("rules/atlas/sym/equal_weights/square/notes.json", '{}')
        self.assertEqual(self.classify(), "normal")


if __name__ == "__main__":
    unittest.main()
