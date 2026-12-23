"""Tests for the bounded Polyquad WV search and descending point counts."""
import json
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import generate_polyquad_wv as wv


class TestStatusOutput(unittest.TestCase):
    def test_parallel_status_lines_are_complete_json_objects(self):
        class SlowStream(io.StringIO):
            def write(self, text):
                for character in text:
                    super().write(character)
                    time.sleep(0.00001)
                return len(text)

        workers = 8
        barrier = threading.Barrier(workers)
        output = SlowStream()

        def emit(index):
            barrier.wait(timeout=5)
            wv.emit_status({"worker": index, "status": "started"})

        with contextlib.redirect_stdout(output), ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(emit, range(workers)))
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), workers)
        records = [json.loads(line) for line in lines]
        self.assertEqual({record["worker"] for record in records}, set(range(workers)))
        self.assertTrue(all(record["status"] == "started" for record in records))


class TestAttemptProtocol(unittest.TestCase):
    def test_candidate_survives_process_failure_after_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.sqlite"
            binary = Path(tmp) / "fake-polyquad"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('PQWV_START 1', flush=True)\n"
                "if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                "print('PQWV_ATTEMPT 1', flush=True)\n"
                "print('PQWV_CANDIDATE 1', flush=True)\n"
                "print('good-orbit', flush=True)\n"
                "print('PQWV_END', flush=True)\n"
                "if sys.stdin.readline().strip() != 'ACCEPT': sys.exit(4)\n"
                "sys.exit(23)\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            rule = {"id": "valid", "points": 7}
            with patch.object(wv, "make_rule", return_value=(rule, 0.125)):
                with self.assertRaises(RuntimeError):
                    wv.search_attempts(str(binary), "triangle", 3, 7, 42, 100, 800, 1e-12, ledger=ledger)
            with patch.object(wv.subprocess, "Popen", side_effect=AssertionError("cached result must not start a process")):
                result = wv.search_attempts(str(binary), "triangle", 3, 7, 999, 100, 800, 1e-12, ledger=ledger)
            self.assertEqual(result, (rule, 0.125, 1, "accepted"))

    def test_concurrent_searches_share_one_100_start_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.sqlite"
            counter = Path(tmp) / "counter.txt"
            binary = Path(tmp) / "fake-polyquad"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import sys, time\n"
                f"counter = {str(counter)!r}\n"
                "for n in range(1, 101):\n"
                "    print('PQWV_START', n, flush=True)\n"
                "    if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                "    with open(counter, 'a') as f: f.write('x')\n"
                "    time.sleep(0.001)\n"
                "    print('PQWV_ATTEMPT', n, flush=True)\n"
                "print('PQWV_DONE 100 exhausted', flush=True)\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            barrier = threading.Barrier(2)

            def search(seed):
                barrier.wait(timeout=5)
                return wv.search_attempts(str(binary), "triangle", 3, 7, seed, 100, 800, 1e-12, ledger=ledger)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(search, [123, 456]))
            self.assertEqual(results, [(None, None, 100, "exhausted")] * 2)
            self.assertEqual(len(counter.read_text(encoding="utf-8")), 100)

    def test_interrupted_reservation_counts_toward_global_100(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.sqlite"
            interrupted = Path(tmp) / "interrupted"
            interrupted.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "print('PQWV_START 1', flush=True)\n"
                "if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                "print('PQWV_ATTEMPT 1', flush=True)\n"
                "print('PQWV_START 2', flush=True)\n"
                "if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                "sys.exit(23)\n",
                encoding="utf-8",
            )
            interrupted.chmod(0o755)
            with self.assertRaises(RuntimeError):
                wv.search_attempts(str(interrupted), "triangle", 3, 7, 42, 100, 800, 1e-12, ledger=ledger)

            restarted = Path(tmp) / "restarted"
            counter = Path(tmp) / "counter.txt"
            restarted.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                f"counter = {str(counter)!r}\n"
                "for n in range(1, 101):\n"
                "    print('PQWV_START', n, flush=True)\n"
                "    reply = sys.stdin.readline().strip()\n"
                "    if reply == 'STOP':\n"
                "        print('PQWV_DONE', n - 1, 'exhausted', flush=True)\n"
                "        break\n"
                "    if reply != 'START': sys.exit(4)\n"
                "    with open(counter, 'a') as f: f.write('x')\n"
                "    print('PQWV_ATTEMPT', n, flush=True)\n"
                "else:\n"
                "    print('PQWV_DONE 100 exhausted', flush=True)\n",
                encoding="utf-8",
            )
            restarted.chmod(0o755)
            result = wv.search_attempts(str(restarted), "triangle", 3, 7, 999, 100, 800, 1e-12, ledger=ledger)
            self.assertEqual(result, (None, None, 100, "exhausted"))
            self.assertEqual(len(counter.read_text(encoding="utf-8")), 98)
            with patch.object(wv.subprocess, "Popen", side_effect=AssertionError("budget exhausted")):
                again = wv.search_attempts(str(restarted), "triangle", 3, 7, 1000, 100, 800, 1e-12, ledger=ledger)
            self.assertEqual(again, (None, None, 100, "exhausted"))

    def test_bad_attempt_count_is_an_error_not_an_exhausted_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "fake-polyquad"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "print('PQWV_START 2', flush=True)\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            with self.assertRaises(RuntimeError):
                wv.search_attempts(str(binary), "triangle", 3, 7, 42, 100, 800, 1e-12, ledger=Path(tmp) / "ledger.sqlite")

    def test_exhausted_and_no_decompositions_are_distinct(self):
        for used, status in ((100, "exhausted"), (0, "no_decompositions")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                binary = Path(tmp) / "fake-polyquad"
                binary.write_text(
                    "#!/usr/bin/env python3\n"
                    "import sys\n"
                    f"for n in range(1, {used} + 1):\n"
                    "    print('PQWV_START', n, flush=True)\n"
                    "    if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                    "    print('PQWV_ATTEMPT', n, flush=True)\n"
                    f"print('PQWV_DONE {used} {status}', flush=True)\n",
                    encoding="utf-8",
                )
                binary.chmod(0o755)
                self.assertEqual(
                    wv.search_attempts(str(binary), "triangle", 3, 7, 42, 100, 800, 1e-12, ledger=Path(tmp) / "ledger.sqlite"),
                    (None, None, used, status),
                )

    def test_rejects_bad_candidate_then_accepts_valid_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "fake-polyquad"
            log = Path(tmp) / "invocation.json"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                f"log = {str(log)!r}\n"
                "print('PQWV_START 1', flush=True)\n"
                "if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                "print('PQWV_ATTEMPT 1', flush=True)\n"
                "print('PQWV_CANDIDATE 1', flush=True)\n"
                "print('bad-orbit', flush=True)\n"
                "print('PQWV_END', flush=True)\n"
                "first = sys.stdin.readline().strip()\n"
                "print('PQWV_START 2', flush=True)\n"
                "if sys.stdin.readline().strip() != 'START': sys.exit(4)\n"
                "print('PQWV_ATTEMPT 2', flush=True)\n"
                "print('PQWV_CANDIDATE 2', flush=True)\n"
                "print('good-orbit', flush=True)\n"
                "print('PQWV_END', flush=True)\n"
                "second = sys.stdin.readline().strip()\n"
                "with open(log, 'w') as f:\n"
                "    json.dump({'args': sys.argv[1:], 'seed': os.environ.get('POLYQUAD_SEED'), 'replies': [first, second]}, f)\n"
                "print('PQWV_DONE 2 accepted', flush=True)\n",
                encoding="utf-8",
            )
            binary.chmod(0o755)
            expected_rule = {"id": "valid", "points": 7}

            def validate(binary_arg, domain, degree, orbit, seed):
                self.assertEqual((binary_arg, domain, degree, seed), (str(binary), "triangle", 3, 42))
                if orbit.strip() == "bad-orbit":
                    raise ValueError("bad candidate")
                self.assertEqual(orbit.strip(), "good-orbit")
                return expected_rule, 0.125

            with patch.object(wv, "make_rule", side_effect=validate):
                result = wv.search_attempts(str(binary), "triangle", 3, 7, 42, 100, 800, 1e-12, ledger=Path(tmp) / "ledger.sqlite")

            self.assertEqual(result, (expected_rule, 0.125, 2, "accepted"))
            invocation = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual(invocation["replies"], ["REJECT", "ACCEPT"])
            self.assertEqual(invocation["seed"], "42")
            args = invocation["args"]
            self.assertEqual(args[args.index("--attempts") + 1], "100")
            self.assertEqual(args[args.index("-m") + 1], "800")
            self.assertEqual(args[args.index("-n") + 1], "7")
            self.assertEqual(args[args.index("-q") + 1], "3")
            self.assertEqual(args[args.index("-s") + 1], "tri")
            self.assertIn("-p", args)
            with patch.object(wv.subprocess, "Popen", side_effect=AssertionError("cached result must not start a process")):
                cached = wv.search_attempts(str(binary), "triangle", 3, 7, 77, 100, 800, 1e-12, ledger=Path(tmp) / "ledger.sqlite")
            self.assertEqual(cached, (expected_rule, 0.125, 2, "accepted"))


class TestCandidateStorage(unittest.TestCase):
    def test_collision_preserves_existing_rule_and_reuses_identical_candidate(self):
        rule = {"id": "test-rule", "dimension": 2, "nodes": [[0.3, 0.3]], "weights": [0.5]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            original = out / "test-rule.json"
            original.write_text("existing original\n", encoding="utf-8")
            candidate = wv.save_candidate(out, rule)
            self.assertEqual(original.read_text(encoding="utf-8"), "existing original\n")
            self.assertNotEqual(candidate, original)
            self.assertEqual(candidate.name, original.name)
            self.assertEqual(candidate.parent.parent, out)
            self.assertEqual(json.loads(candidate.read_text())["nodes"], [[0.3, 0.3, 0.5]])
            self.assertEqual(wv.save_candidate(out, rule), candidate)
            self.assertEqual(len(list(out.rglob("test-rule.json"))), 2)


class TestDescendingSearch(unittest.TestCase):
    def test_saves_success_before_continuing_and_stops_after_exhaustion(self):
        rule = {"id": "test-seven", "points": 7}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calls = []

            def search(binary, domain, degree, points, seed, attempts, maxfev, tolerance, ledger=None):
                self.assertEqual(ledger, out / "ledger.sqlite")
                calls.append((binary, domain, degree, points, seed, attempts, maxfev, tolerance))
                if points == 7:
                    return rule, 0.1, 3, "accepted"
                self.assertTrue((out / "test-seven.json").exists())
                if points == 6:
                    return None, None, 0, "no_decompositions"
                if points == 5:
                    return None, None, 100, "exhausted"
                self.fail(f"Unexpected point count {points}")

            def write(path, saved_rule):
                self.assertEqual(saved_rule, rule)
                Path(path).write_text("saved", encoding="utf-8")

            with patch.object(wv, "search_attempts", side_effect=search), patch.object(
                wv, "write_rule", side_effect=write
            ):
                results = wv.search_descending("fake", "triangle", 3, 7, 42, 100, 800, 1e-12, out, ledger=out / "ledger.sqlite")

            self.assertEqual(results, [(7, 3, "accepted"), (6, 0, "no_decompositions"), (5, 100, "exhausted")])
            self.assertEqual([call[3] for call in calls], [7, 6, 5])
            self.assertTrue(all(call[0:3] == ("fake", "triangle", 3) for call in calls))
            self.assertTrue(all(call[5:] == (100, 800, 1e-12) for call in calls))
            self.assertEqual([call[4] for call in calls], [42, 43, 44])
            records = [json.loads(line) for line in (out / "search-triangle-3-42.jsonl").read_text().splitlines()]
            self.assertEqual([record["points"] for record in records], [7, 6, 5])
            self.assertEqual([record["status"] for record in records], ["accepted", "no_decompositions", "exhausted"])

    def test_descending_never_searches_zero_points(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(wv, "search_attempts", return_value=(None, None, 0, "no_decompositions")) as search:
                results = wv.search_descending("fake", "triangle", 1, 1, 42, 100, 800, 1e-12, Path(tmp), ledger=Path(tmp) / "ledger.sqlite")
            self.assertEqual(results, [(1, 0, "no_decompositions")])
            self.assertEqual(search.call_count, 1)
            self.assertEqual(search.call_args.args[3], 1)


if __name__ == "__main__":
    unittest.main()
