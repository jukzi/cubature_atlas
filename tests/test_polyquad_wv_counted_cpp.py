"""Integration tests for the counted Polyquad C++ protocol.

Set POLYQUAD_WV_BINARY to a binary built after applying
code/patch_polyquad_wv_attempts.py. These tests run real minimisations.
"""

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from generate_polyquad_wv import make_rule


BINARY = os.environ.get("POLYQUAD_WV_BINARY")


@unittest.skipUnless(BINARY, "Set POLYQUAD_WV_BINARY to a patched Polyquad executable")
class CountedCppTests(unittest.TestCase):
    def run_search(self, degree, points, attempts, decisions, tolerance="1e-12"):
        command = [BINARY, "find", "-s", "tri", "-q", str(degree), "-n", str(points),
                   "-p", "-m", "10000", "-t", tolerance, "-P", "17",
                   "--attempts", str(attempts)]
        environment = dict(os.environ, POLYQUAD_SEED="123")
        result = subprocess.run(command, input=decisions, capture_output=True,
                                text=True, env=environment, check=True, timeout=30)
        return result.stdout

    def test_limit_counts_exactly_100_completed_starts(self):
        output = self.run_search(2, 3, 100, "START\nREJECT\n" * 100, "1e99")
        starts = [int(value) for value in re.findall(r"^PQWV_ATTEMPT (\d+)$", output, re.M)]
        self.assertEqual(starts, list(range(1, 101)))
        self.assertEqual(output.count("PQWV_CANDIDATE "), 100)
        self.assertTrue(output.endswith("PQWV_DONE 100 exhausted\n"))

    def test_reject_then_accept_stops_at_second_start(self):
        output = self.run_search(2, 3, 100, "START\nREJECT\nSTART\nACCEPT\n", "1e99")
        self.assertTrue(output.endswith("PQWV_DONE 2 accepted\n"))
        self.assertNotIn("PQWV_ATTEMPT 3\n", output)
        records = re.findall(r"PQWV_CANDIDATE \d+\n(.*?)PQWV_END\n", output, re.S)
        self.assertEqual(len(records), 2)
        # Test the Atlas gate on known interior and boundary orbit records.
        # The specific sequence of numerical starts can vary by compiler.
        with self.assertRaises(ValueError):
            make_rule(BINARY, "triangle", 2, "0 1 0\n0.5", 123)
        rule, margin = make_rule(BINARY, "triangle", 2,
                                 "0 1 0\n0.16666666666666666", 123)
        self.assertEqual(rule["points"], 3)
        self.assertGreater(margin, 0)

    def test_limit_rejects_zero_and_more_than_100(self):
        for attempts in (0, 101):
            with self.subTest(attempts=attempts):
                command = [BINARY, "find", "-s", "tri", "-q", "2", "-n", "3",
                           "-p", "--attempts", str(attempts)]
                result = subprocess.run(command, input="", capture_output=True,
                                        text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("PQWV_ATTEMPT", result.stdout)

    def test_stop_before_start_respects_shared_budget(self):
        output = self.run_search(2, 3, 100, "STOP\n")
        self.assertEqual(output, "PQWV_START 1\nPQWV_DONE 0 exhausted\n")
        output = self.run_search(2, 3, 100, "START\nREJECT\nSTOP\n", "1e99")
        self.assertEqual(output.count("PQWV_ATTEMPT "), 1)
        self.assertTrue(output.endswith("PQWV_START 2\nPQWV_DONE 1 exhausted\n"))

    def test_no_decomposition_needs_no_start(self):
        output = self.run_search(1, 2, 100, "")
        self.assertEqual(output, "PQWV_DONE 0 no_decompositions\n")

    def test_all_small_decompositions_are_considered(self):
        output = self.run_search(3, 13, 3, "START\nREJECT\n" * 3, "1e99")
        records = re.findall(r"PQWV_CANDIDATE \d+\n(.*?)PQWV_END\n", output, re.S)
        layouts = {record.splitlines()[0] for record in records}
        self.assertEqual(layouts, {"1 4 0", "1 2 1", "1 0 2"})
        self.assertTrue(output.endswith("PQWV_DONE 3 exhausted\n"))

    def test_sampling_more_than_limit_is_seeded_and_without_replacement(self):
        command = [BINARY, "find", "-s", "pyr", "-q", "3", "-n", "48",
                   "-p", "-m", "1", "-t", "1e99", "-P", "17",
                   "--attempts", "10"]

        def run(seed):
            environment = dict(os.environ, POLYQUAD_SEED=str(seed))
            result = subprocess.run(command, input="START\nREJECT\n" * 10,
                                    capture_output=True, text=True, check=True,
                                    env=environment, timeout=30)
            records = re.findall(r"PQWV_CANDIDATE \d+\n([^\n]+)", result.stdout)
            layouts = [tuple(map(int, item.split())) for item in records]
            self.assertEqual(len(layouts), 10)
            self.assertEqual(len(set(layouts)), 10)
            for center, axis, diagonal, general in layouts:
                self.assertEqual(center + 4 * axis + 4 * diagonal + 8 * general, 48)
            return layouts

        first = run(123)
        self.assertEqual(first, run(123))
        self.assertNotEqual(first, run(124))

    @unittest.skipUnless(os.environ.get("POLYQUAD_WV_LARGE_TEST"),
                         "Set POLYQUAD_WV_LARGE_TEST to run the large memory test")
    def test_large_pyramid_sampling_uses_bounded_memory(self):
        if not sys.platform.startswith("linux"):
            self.skipTest("Peak RSS units in this test are Linux-specific")
        wrapper = ("import resource, subprocess, sys; "
                   "r=subprocess.run(sys.argv[1:], input=sys.stdin.read(), "
                   "text=True, capture_output=True); "
                   "sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); "
                   "print('PEAK_RSS_KIB', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, file=sys.stderr); "
                   "sys.exit(r.returncode)")
        command = [sys.executable, "-c", wrapper, BINARY, "find", "-s", "pyr",
                   "-q", "32", "-n", "4912", "-p", "-m", "1", "-t", "1e-12",
                   "-P", "17", "--attempts", "100"]
        environment = dict(os.environ, POLYQUAD_SEED="123")
        result = subprocess.run(command, input="STOP\n", capture_output=True,
                                text=True, env=environment, check=True, timeout=300)
        self.assertEqual(result.stdout, "PQWV_START 1\nPQWV_DONE 0 exhausted\n")
        peak_kib = int(result.stderr.strip().splitlines()[-1].split()[-1])
        self.assertLess(peak_kib, 256 * 1024)

    def test_round_robin_and_seed_are_reproducible(self):
        first = self.run_search(3, 7, 6, "START\nREJECT\n" * 6, "1e99")
        second = self.run_search(3, 7, 6, "START\nREJECT\n" * 6, "1e99")
        self.assertEqual(first, second)
        records = re.findall(r"PQWV_CANDIDATE \d+\n(.*?)PQWV_END\n", first, re.S)
        layouts = [record.splitlines()[0] for record in records]
        self.assertEqual(len(layouts), 6)
        self.assertEqual(len(set(layouts)), 2)
        self.assertEqual(layouts[0::2], [layouts[0]] * 3)
        self.assertEqual(layouts[1::2], [layouts[1]] * 3)


if __name__ == "__main__":
    unittest.main()
