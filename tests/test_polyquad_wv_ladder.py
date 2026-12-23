"""Tests for the per-domain Polyquad WV ladder."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import search_polyquad_wv_ladder as ladder


class TestPolyquadWVLadder(unittest.TestCase):
    def test_closed_degree_recovers_last_valid_record_before_incomplete_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            directory = out / "cube" / "11"
            directory.mkdir(parents=True)
            log = directory / "search-cube-11-123.jsonl"
            record = {"domain": "cube", "degree": 11, "points": 95,
                      "attempts": 100, "status": "exhausted", "best_found": 96}
            log.write_text(
                json.dumps({**record, "points": 96, "status": "accepted", "attempts": 1}) + "\n"
                + json.dumps(record) + "\n"
                + '{"domain":"cube","degree":11,"status":', encoding="utf-8")
            self.assertEqual(ladder.closed_degree(out, "cube", 11), record)

    def test_closed_degree_requires_100_exhausted_attempts_for_same_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            directory = out / "cube" / "11"
            directory.mkdir(parents=True)
            log = directory / "search-cube-11-123.jsonl"
            base = {"domain": "cube", "degree": 11, "points": 95,
                    "attempts": 99, "status": "exhausted"}
            cases = [base, {**base, "status": "accepted", "attempts": 100},
                     {**base, "domain": "tetra", "attempts": 100},
                     {**base, "degree": 10, "attempts": 100},
                     {**base, "attempts": True}, {**base, "attempts": "100"}]
            for record in cases:
                with self.subTest(record=record):
                    log.write_text(json.dumps(record) + "\n", encoding="utf-8")
                    self.assertIsNone(ladder.closed_degree(out, "cube", 11))
            self.assertIsNone(ladder.closed_degree(out, "cube", 10))

    def test_closed_degree_selects_latest_record_across_seed_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            directory = out / "cube" / "11"
            directory.mkdir(parents=True)
            base = {"domain": "cube", "degree": 11, "points": 95,
                    "attempts": 100, "status": "exhausted"}
            older = {**base, "time_utc": "2026-01-01T00:00:00+00:00"}
            latest = {**base, "points": 89, "time_utc": "2026-02-01T00:00:00+00:00"}
            (directory / "search-cube-11-999.jsonl").write_text(json.dumps(older) + "\n", encoding="utf-8")
            (directory / "search-cube-11-1.jsonl").write_text(json.dumps(latest) + "\n", encoding="utf-8")
            self.assertEqual(ladder.closed_degree(out, "cube", 11), latest)

    def test_closed_degree_is_not_restarted_after_baseline_improves(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            directory = out / "cube" / "11"
            directory.mkdir(parents=True)
            record = {"domain": "cube", "degree": 11, "points": 95,
                      "attempts": 100, "status": "exhausted", "best_found": 96}
            (directory / "search-cube-11-123.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            statuses = []

            def load(root, domain, proven_only=False):
                if not proven_only:
                    return {11: 110}
                return {11: 90} if root.name == "minimal_fully_symmetric" else {}

            def descend(binary, domain, degree, start, seed, attempts, maxfev, tolerance, dest, ledger=None):
                self.assertNotEqual(degree, 11, "completed degree was restarted from the new baseline")
                return [(start, 100, "exhausted")]

            with patch.object(ladder, "existing_points", side_effect=load), \
                    patch.object(ladder, "search_descending", side_effect=descend), \
                    patch.object(ladder, "emit", side_effect=statuses.append):
                ladder.run_domain("cube", 11, Path(tmp) / "polyquad_wv", out,
                                  "bin", 123, 100, 10000, 1e-12, ledger=out / "ledger")
            self.assertEqual(statuses[-1]["degree"], 11)

    def test_exact_degree_baseline_and_best_of_multiple_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            domain = root / "cube"
            domain.mkdir()
            for name, degree, points in [("a", 2, 8), ("b", 2, 6), ("c", 4, 14)]:
                (domain / (name + ".json")).write_text(json.dumps({
                    "domain": "cube", "degree": degree, "points": points}))
            self.assertEqual(ladder.existing_points(root, "cube"), {2: 6, 4: 14})

    def test_status_uses_only_actual_attempts_and_moves_to_next_degree(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calls = []
            statuses = []

            def descend(binary, domain, degree, start, seed, attempts, maxfev, tolerance, dest, ledger=None):
                calls.append((domain, degree, start, seed, attempts, maxfev, dest))
                if degree == 2:
                    return [(7, 4, "accepted"), (6, 0, "no_decompositions"), (5, 100, "exhausted")]
                return [(13, 0, "no_decompositions"), (12, 100, "exhausted")]

            with patch.object(ladder, "existing_points", return_value={1: 1, 2: 8, 4: 14}), \
                    patch.object(ladder, "search_descending", side_effect=descend), \
                    patch.object(ladder, "emit", side_effect=statuses.append):
                ladder.run_domain("cube", 4, out, out, "binary", 19, 100, 10000, 1e-12)
            self.assertEqual([x[1:3] for x in calls], [(2, 7), (3, 13), (4, 13)])
            self.assertEqual([x["status"] for x in statuses],
                             ["one_point", "exhausted", "exhausted", "exhausted"])
            self.assertEqual(statuses[1]["best_points"], 7)
            self.assertEqual(statuses[1]["smallest_attempted_points"], 5)
            self.assertEqual(statuses[3]["smallest_attempted_points"], 12)
            self.assertEqual(statuses[2]["best_points"], 14)
            self.assertIsNone(statuses[0]["smallest_attempted_points"])
            self.assertEqual(calls[0][-1], out / "cube" / "2")

    def test_search_failure_has_degree_context(self):
        with patch.object(ladder, "existing_points", return_value={1: 8}), \
                patch.object(ladder, "search_descending", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "cube degree 1, starting points 7: failure"):
                ladder.run_domain("cube", 1, Path("/tmp"), Path("/tmp"), "bin", 1, 100, 10000, 1e-12)

    def test_domain_failure_does_not_prevent_other_domains_and_exit_is_nonzero(self):
        seen = []
        errors = []

        def run(domain, *args):
            seen.append(domain)
            if domain == "cube":
                raise RuntimeError("failed with context")

        def report(record, stream=None):
            errors.append(record)

        with tempfile.TemporaryDirectory() as tmp, patch.object(ladder, "run_domain", side_effect=run), \
                patch.object(ladder, "emit", side_effect=report):
            result = ladder.main(["--max-degree", "2", "--out", tmp])
        self.assertEqual(result, 1)
        self.assertEqual(set(seen), set(ladder.DOMAINS))
        self.assertEqual(errors[0]["domain"], "cube")
        self.assertIn("failed with context", errors[0]["error"])

    def test_domains_run_in_parallel_with_default_attempt_limit(self):
        barrier = threading.Barrier(len(ladder.DOMAINS), timeout=5)
        seen = []

        def run(domain, max_degree, rules_root, out, binary, seed, attempts, maxfev, tolerance, ledger):
            seen.append((domain, attempts, maxfev))
            barrier.wait()

        with tempfile.TemporaryDirectory() as tmp, patch.object(ladder, "run_domain", side_effect=run):
            result = ladder.main(["--max-degree", "1", "--out", tmp])
        self.assertEqual(result, 0)
        self.assertEqual(set(seen), {(domain, 100, 10000) for domain in ladder.DOMAINS})

    def test_external_proven_cube_rule_is_tried_before_smaller_counts(self):
        statuses = []
        calls = []
        ledger = Path("/tmp/test-shared-ledger")

        def load(root, domain, proven_only=False):
            if not proven_only:
                return {11: 110}
            if root.name == "minimal_fully_symmetric":
                return {11: 90}
            return {}

        def descend(binary, domain, degree, start, seed, attempts, maxfev, tolerance, dest, ledger=None):
            calls.append((degree, start, ledger))
            return [(start, 100, "exhausted")]

        with patch.object(ladder, "existing_points", side_effect=load), \
                patch.object(ladder, "search_descending", side_effect=descend), \
                patch.object(ladder, "emit", side_effect=statuses.append):
            ladder.run_domain("cube", 11, Path("/tmp/polyquad_wv"), Path("/tmp"),
                              "bin", 123, 100, 10000, 1e-12, ledger=ledger)
        self.assertIn((11, 90, ledger), calls)
        self.assertEqual(statuses[10]["wv_points"], 110)
        self.assertEqual(statuses[10]["external_points"], 90)
        self.assertEqual(statuses[10]["starting_points"], 90)
        self.assertEqual(statuses[10]["baseline_source"], "proven_external")
        self.assertEqual(statuses[10]["best_points"], 90)
        self.assertEqual(statuses[10]["best_source"], "proven_external")

    def test_external_rules_require_proven_positive_full_symmetry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            domain = root / "cube"
            domain.mkdir()
            for i, status, quality, symmetry, points in [
                    (0, "proven", "PI", "full", 90),
                    (1, "proposed", "PI", "full", 80),
                    (2, "proven", "PO", "full", 70),
                    (3, "proven", "PI", "none", 60)]:
                (domain / f"{i}.json").write_text(json.dumps({
                    "domain": "cube", "degree": 11, "points": points,
                    "status": status, "quality": quality, "symmetry": symmetry}))
            self.assertEqual(ladder.existing_points(root, "cube", proven_only=True), {11: 90})

    def test_pyramid_product_integrates_monomials(self):
        import numpy as np
        from scipy.special import beta

        for degree in (1, 2, 3, 5, 8, 11):
            nodes, weights = ladder.pyramid_product_rule(degree)
            k = (degree + 2) // 2
            self.assertEqual(len(weights), k ** 3)
            self.assertTrue(np.all(weights > 0))
            self.assertTrue(np.all((nodes[:, 2] > 0) & (nodes[:, 2] < 1)))
            self.assertTrue(np.all(np.abs(nodes[:, :2]) < (1 - nodes[:, 2, None])))
            for a in range(degree + 1):
                for b in range(degree + 1 - a):
                    for c in range(degree + 1 - a - b):
                        target = (0 if a % 2 or b % 2 else
                                  4 * beta(c + 1, a + b + 3) / ((a + 1) * (b + 1)))
                        value = np.dot(weights, nodes[:, 0]**a * nodes[:, 1]**b * nodes[:, 2]**c)
                        self.assertAlmostEqual(value, target, delta=3e-14)

    def test_pyramid_fallback_is_distinguished_from_found_rule(self):
        statuses = []
        calls = []
        def descend(binary, domain, degree, start, seed, attempts, maxfev, tolerance, dest, ledger=None):
            calls.append((degree, start))
            return [(start, 100, "exhausted")]
        with patch.object(ladder, "existing_points", return_value={}), \
                patch.object(ladder, "search_descending", side_effect=descend), \
                patch.object(ladder, "emit", side_effect=statuses.append):
            ladder.run_domain("pyramid", 11, Path("/tmp"), Path("/tmp"), "bin", 1, 100, 10000, 1e-12)
        self.assertIn((11, 215), calls)
        self.assertEqual(statuses[10]["baseline_points"], 216)
        self.assertEqual(statuses[10]["baseline_source"], "constructed_upper_bound")
        self.assertEqual(statuses[10]["best_source"], "constructed_upper_bound")

    def test_attempt_limit_above_100_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ladder.main(["--max-degree", "1", "--out", "/tmp", "--attempts", "101"])

    def test_skips_when_no_equal_or_higher_degree_rule_exists(self):
        statuses = []
        with patch.object(ladder, "existing_points", return_value={1: 1}), \
                patch.object(ladder, "search_descending") as search, \
                patch.object(ladder, "emit", side_effect=statuses.append):
            ladder.run_domain("cube", 2, Path("/tmp"), Path("/tmp"), "bin", 1, 100, 10000, 1e-12)
        search.assert_not_called()
        self.assertEqual(statuses[1]["status"], "no_baseline")


if __name__ == "__main__":
    unittest.main()
