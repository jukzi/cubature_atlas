"""Data-only PR search state, bounded results and partial failure handling."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import search_requests as requests
from search_request_schema import validate_ledger, parse_ledger, dump_ledger
from rule_paths import family_rule_files


def row(degree, max_points=14):
    return dict(degree=degree, max_points=max_points, seconds=10, seed=41, status="requested")


class SearchRequests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.folder = self.root / "rules/atlas/asym/equal_weights/disk"
        self.folder.mkdir(parents=True)
        (self.folder.parent / "family.json").write_text('{"id":"equal_weights","role":"own","tag":"EQW"}')
        (self.folder / "search.py").write_text("# wrapper\n")
        self.ledger = self.folder / "search.jsonl"
        self.ledger.write_text("")
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True)

    def commit_requests(self, rows):
        self.ledger.write_text(dump_ledger(rows))
        self.git("add", ".")
        self.git("commit", "-qm", "request")

    def record(self, out, degree, count=3):
        dest = out / f"CA-B2-{degree:02d}-{count}-PI-EQW.json"
        dest.write_text(json.dumps(dict(id=dest.stem, family="equal_weights", domain="disk", degree=degree,
                                         points=count, status="proposed", nodes=[[0,0,1]]*count)))

    def test_multiple_rows_and_result_list(self):
        self.commit_requests([row(3), row(5)])
        calls = []
        def fit(folder, r, out):
            calls.append(r["degree"])
            if r["degree"] == 3:
                self.record(out, 3)
        output = self.root / "artifact"
        with patch.object(requests, "monotonic", side_effect=[10.0, 12.34567, 25.0, 30.0]):
            self.assertEqual(requests.run_requests(self.root, self.base, output, runner=fit, run_id=99), 0)
        self.assertEqual(calls, [3,5])
        manifest = json.loads((output/"manifest.json").read_text())
        self.assertEqual(len(manifest["files"]), 2)
        final = parse_ledger((output/"files"/self.ledger.relative_to(self.root)).read_text())
        self.assertEqual(final[0]["result"], ["CA-B2-03-3-PI-EQW.json"])
        self.assertEqual(final[1]["result"], [])
        self.assertEqual(final[0]["run_id"], 99)
        self.assertIs(type(final[0]["result_seconds"]), int)
        self.assertEqual(final[0]["result_seconds"], 2)
        self.assertEqual(final[1]["result_seconds"], 5)
        self.assertEqual(parse_ledger(self.ledger.read_text())[0]["status"], "requested")
        validate_ledger(final)

    def test_over_cap_keeps_request_pending_and_preserves_completed_work(self):
        self.commit_requests([row(3), row(5,4)])
        def fit(folder, r, out):
            self.record(out, r["degree"], 5)
        output = self.root / "artifact"
        self.assertEqual(requests.run_requests(self.root, self.base, output, runner=fit, run_id=99), 1)
        final = parse_ledger((output/"files"/self.ledger.relative_to(self.root)).read_text())
        self.assertEqual(final[0]["status"], "searched")
        self.assertEqual(final[1]["status"], "requested")
        self.assertNotIn("result_seconds", final[1])
        self.assertGreaterEqual(final[0]["result_seconds"], 0)
        self.assertFalse(any("05-5" in x for x in json.loads((output/"manifest.json").read_text())["files"]))

    def test_terminal_row_not_researched(self):
        done = dict(row(3),status="searched",result=[],run_id=10)
        self.commit_requests([done])
        output = self.root / "artifact"
        self.assertEqual(requests.run_requests(self.root, self.base, output, runner=lambda *args: self.fail("unexpected fit")), 0)
        self.assertEqual(json.loads((output/"manifest.json").read_text()), {"files":[]})

    def test_ledger_not_a_rule(self):
        self.assertEqual(list(family_rule_files(self.root/"rules", "equal_weights")), [])


if __name__ == "__main__":
    unittest.main()
