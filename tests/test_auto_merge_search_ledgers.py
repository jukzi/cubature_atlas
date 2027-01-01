"""Regression tests for completed search-ledger auto-merge eligibility."""
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import auto_merge_rules as amr
from search_request_schema import dump_ledger, parse_ledger, validate_ledger

LEDGER = "rules/atlas/asym/embedded/square/search.jsonl"
RULE = "CA-C2-07-12-PI-EMB"
RULE_PATH = LEDGER.replace("search.jsonl", RULE + ".json")


def request(degree=7, cap=14, seconds=100, seed=3):
    return dict(degree=degree, max_points=cap, seconds=seconds, seed=seed, status="requested")


def searched(source, results=(), run_id=1234):
    return dict(source, status="searched", result=list(results), run_id=run_id)


def ledger(*requests):
    return list(requests)


def change(path=LEDGER, status="added", sha="ledger"):
    return {"filename": path, "status": status, "sha": sha}


def proposed_rule(points=12, extra=2, status="proven"):
    return {
        "id": RULE, "domain": "square", "family": "embedded", "degree": 7,
        "points": points, "status": status, "nodes": [[0, 0, 1]] * points,
        "embedding": {"extra_nodes": [[0, 0, 1]] * extra},
    }


class TestSearchLedgerMerge(unittest.TestCase):
    def problems(self, old, new, files=None, rule=None):
        if files is None:
            files = [change(status="added" if old is None else "modified")]
        import json
        text = "".join(json.dumps(row) + "\n" for row in new)
        with mock.patch.object(amr, "read_main_ledger", return_value=old), \
                mock.patch.object(amr, "read_text_blob", return_value=text), \
                mock.patch.object(amr, "read_blob", return_value=rule):
            return amr.file_problems(files, "o/r")

    def test_completed_no_result_is_allowed_but_pending_is_not(self):
        self.assertEqual(self.problems(None, ledger(searched(request()))), [])
        self.assertIn("outstanding", " ".join(self.problems(None, ledger(request()))))
        self.assertIn("no newly completed", " ".join(self.problems(None, ledger())))

    def test_only_canonical_path_and_add_or_modify(self):
        for path in (LEDGER.replace("/embedded/", "/PI/").replace("/asym/", "/sym/") + ".bak",
                     "rules/atlas/asym/PI/interval/search.jsonl",
                     "rules/atlas/asym/PI/line_gauss/search.jsonl",
                     "rules/atlas/asym/PI/sphere3/search.jsonl",
                     "rules/literature/2d/square/asym/test_2020/search.jsonl",
                     "rules/other/square/search.jsonl"):
            self.assertFalse(amr.is_search_path(path))
        self.assertTrue(amr.is_search_path("rules/atlas/asym/equal_weights/hypersphere/search.jsonl"))
        for status in ("removed", "renamed", "copied"):
            self.assertTrue(self.problems(None, ledger(), [change(status=status)]))
        renamed = dict(change(path=RULE_PATH, status="renamed"), previous_filename=LEDGER)
        self.assertTrue(self.problems(None, ledger(), [renamed]))

    def test_one_current_row_per_degree_and_completed_requeue(self):
        finished = searched(request())
        pending = request(degree=9, seed=4)
        self.assertEqual(self.problems(ledger(finished, pending),
                                       ledger(finished, searched(pending))), [])
        self.assertEqual(self.problems(ledger(finished),
                                       ledger(searched(request(seed=5), run_id=1235))), [])
        self.assertEqual(self.problems(ledger(finished),
                                       ledger(searched(request(), run_id=1235))), [])
        self.assertTrue(self.problems(ledger(finished), ledger(searched(request(seed=6)))))
        self.assertTrue(self.problems(ledger(finished), ledger(dict(finished, result=[RULE + ".json"]))))
        self.assertTrue(self.problems(ledger(finished, pending), ledger(searched(pending))))
        self.assertTrue(self.problems(ledger(finished), ledger(finished)))

    def test_schema_refuses_invalid_or_duplicate_requests(self):
        for row in (dict(request(), degree=True), dict(request(), seconds=0),
                    dict(request(), extra="bad"), dict(searched(request()), rule=RULE),
                    dict(searched(request()), result="bad_result"),
                    searched(request(), ["../" + RULE + ".json"]),
                    searched(request(), ["../search.jsonl"]),
                    searched(request(), ["folder/" + RULE + ".json"]),
                    searched(request(), ["foo.json"]),
                    searched(request(), [RULE + ".json", RULE + ".json"]),
                    dict(searched(request()), run_id=True)):
            with self.assertRaises(ValueError):
                validate_ledger(ledger(row))
        with self.assertRaises(ValueError):
            validate_ledger(ledger(request(), request(seed=99)))
        self.assertTrue(self.problems(None, ledger(dict(searched(request()), run_id=0))))
        missing_run = searched(request())
        del missing_run["run_id"]
        self.assertIn("run_id", " ".join(self.problems(None, ledger(missing_run))))

    def test_found_requires_same_pr_proven_rule_and_union_cap(self):
        row = searched(request(), [RULE + ".json"])
        files = [change(), change(RULE_PATH, sha="new-rule"),
                 change(RULE_PATH[:-5] + ".proof", sha="proof")]
        self.assertEqual(self.problems(None, ledger(row), files, proposed_rule()), [])
        self.assertTrue(self.problems(None, ledger(row), files[:1], proposed_rule()))
        self.assertTrue(self.problems(None, ledger(row), files[:2], proposed_rule()))
        self.assertIn("above search cap", " ".join(self.problems(None, ledger(row), files,
                                                               proposed_rule(extra=3))))
        self.assertIn("not proven", " ".join(self.problems(None, ledger(row), files,
                                                           proposed_rule(status="proposed"))))
        self.assertIn("disagrees", " ".join(self.problems(None, ledger(row), files,
                                                          dict(proposed_rule(), degree=9))))
        other = RULE_PATH.replace("12-PI", "13-PI")
        ambiguous = files + [change(other, sha="new-rule"), change(other[:-5] + ".proof")]
        self.assertIn("unlisted", " ".join(self.problems(None, ledger(row), ambiguous,
                                                        proposed_rule())))
        self.assertIn("newly added", " ".join(self.problems(None, ledger(searched(
            request(), [other.rsplit("/", 1)[-1]])), files, proposed_rule())))

    def test_multiple_listed_results_and_no_unlisted_rule_changes(self):
        second = RULE.replace("12-PI", "13-PI")
        second_path = RULE_PATH.replace(RULE, second)
        row = searched(request(), [RULE + ".json", second + ".json"])
        files = [change(), change(RULE_PATH, sha="first"), change(RULE_PATH[:-5] + ".proof"),
                 change(second_path, sha="second"), change(second_path[:-5] + ".proof")]
        blobs = {
            "ledger": dump_ledger(ledger(row)),
            "first": proposed_rule(),
            "second": dict(proposed_rule(13, 1), id=second),
        }
        with mock.patch.object(amr, "read_main_ledger", return_value=None), \
                mock.patch.object(amr, "read_text_blob", side_effect=lambda repo, sha: blobs[sha]), \
                mock.patch.object(amr, "read_blob", side_effect=lambda repo, sha: blobs[sha]):
            self.assertEqual(amr.file_problems(files, "o/r"), [])
            blobs["ledger"] = dump_ledger(ledger(searched(request(), [second + ".json"])))
            self.assertIn("unlisted", " ".join(amr.file_problems(files, "o/r")))
            blobs["ledger"] = dump_ledger(ledger(searched(request())))
            self.assertIn("unlisted", " ".join(amr.file_problems(files, "o/r")))

    def test_jsonl_roundtrip_and_reject_duplicate_fields(self):
        rows = [request(), searched(request(degree=9))]
        data = dump_ledger(rows)
        self.assertEqual(len(data.splitlines()), 2)
        self.assertEqual(parse_ledger(data), rows)
        self.assertEqual(parse_ledger(""), [])
        self.assertEqual(dump_ledger([]), "")
        with self.assertRaises(ValueError):
            parse_ledger('{"degree":1,"degree":2}\n')
        with self.assertRaises(ValueError):
            parse_ledger('{"version":1,"requests":[]}\n')
        self.assertFalse(amr.is_search_path(LEDGER.replace(".jsonl", ".json")))

    def test_result_seconds_is_optional_terminal_nonnegative_integer(self):
        old = searched(request())
        self.assertEqual(parse_ledger(dump_ledger([old])), [old])
        for duration in (0, 1, 360, 361):
            new = dict(old, result_seconds=duration)
            self.assertEqual(parse_ledger(dump_ledger([new])), [new])
            self.assertEqual(self.problems(None, ledger(new)), [])
        for duration in (-1, -0.5, 0.001, 360.0, True, None, "1.5", float("nan"), float("inf"), float("-inf")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                validate_ledger([dict(old, result_seconds=duration)])
        with self.assertRaises(ValueError):
            validate_ledger([dict(request(), result_seconds=1)])

    def test_symmetric_embedded_uses_pair_cost(self):
        old = proposed_rule(12, 0)
        new = proposed_rule(11, 3)
        old["family"] = new["family"] = "symmetric_embedded"
        old["embedding"]["points"] = 5
        new["embedding"]["points"] = 5
        self.assertIn("more embedded", amr.improvement_problem(old, new))

    def test_ledger_only_does_not_authorize_unrelated_changes(self):
        row = searched(request())
        self.assertTrue(self.problems(None, ledger(row), [change(), change(RULE_PATH, status="removed")]))
        self.assertTrue(self.problems(None, ledger(row), [change(), change("tools/evil.py")]))
        self.assertTrue(self.problems(None, ledger(row), [change(), change(RULE_PATH[:-5] + ".proof")]))
        self.assertTrue(self.problems(ledger(request()), ledger(row), [change(status="added")]))
        self.assertTrue(self.problems(None, ledger(row), [change(status="modified")]))


if __name__ == "__main__":
    unittest.main()
