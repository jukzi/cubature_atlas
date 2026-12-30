import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import auto_merge_rules as amr


def _make_pr(number, sha, author="jukzi", base="main", state="open", draft=False,
             head_repo="jukzi/cubature_atlas", labels=()):
    return {
        "number": number,
        "state": state,
        "draft": draft,
        "base": {"ref": base},
        "head": {
            "sha": sha,
            "repo": None if head_repo is None else {"full_name": head_repo},
        },
        "user": {"login": author},
        "labels": [{"name": name} for name in labels],
    }


class TestAutoMergeRules(unittest.TestCase):
    def test_interpolation_rules_are_recognized_but_still_require_review(self):
        stem = "rules/literature/2d/triangle/interpolation/vioreanu_rokhlin_2014/CA-T2-33-231-PI-VR"
        files = [{"filename": stem + suffix, "status": "added"}
                 for suffix in (".json", ".proof")]
        self.assertTrue(all(amr.RULE_FILE.fullmatch(f["filename"]) for f in files))
        problems = amr.file_problems(files)
        self.assertEqual(len(problems), 2)
        self.assertTrue(all("literature family requires manual review" in p for p in problems))
        self.assertFalse(amr.RULE_FILE.fullmatch(stem.replace("/interpolation/", "/other/") + ".json"))

    def test_file_problems_valid_rule_and_proof(self):
        files = [
            {"filename": "rules/atlas/asym/PI/cube/CA-C3-49-5363-PI-MPC.json", "status": "added"},
            {"filename": "rules/atlas/asym/PI/cube/CA-C3-49-5363-PI-MPC.proof", "status": "added"},
        ]
        self.assertEqual(amr.file_problems(files), [])

    def test_literature_paths_require_manual_review(self):
        for status in ("added", "modified", "removed", "renamed"):
            path = "rules/patterson_1968/interval/test.json"
            change = {"filename": path, "status": status}
            if status == "renamed":
                change.update(previous_filename=path, filename="rules/own/interval/new.json")
            self.assertTrue(any("literature" in p for p in amr.file_problems([change])))

    def test_file_problems_rejects_non_rule_file(self):
        files = [
            {"filename": "rules/atlas/asym/PI/cube/CA-C3-49-5363-PI-MPC.json", "status": "added"},
            {"filename": "rules/atlas/asym/PI/cube/CA-C3-49-5363-PI-MPC.proof", "status": "added"},
            {"filename": "tools/auto_merge_rules.py", "status": "modified"},
        ]
        problems = amr.file_problems(files)
        self.assertIn("not a rule file: tools/auto_merge_rules.py", problems)

    def test_embedding_cost_prefers_union_then_lower_count(self):
        def pair(high,shared,extra):
            return {"family":"embedded","domain":"square","degree":5,"quality":"PI",
                    "nodes":[[i,0,1/high] for i in range(high)],
                    "embedding":{"degree":3,"points":shared+extra,
                                 "weights":[[i,1/(shared+extra)] for i in range(shared)],
                                 "extra_nodes":[[i,1,1/(shared+extra)] for i in range(extra)]}}
        self.assertIsNone(amr.improvement_problem(pair(12,5,0),pair(10,4,1)))
        self.assertIn("more embedded",amr.improvement_problem(pair(10,4,1),pair(9,4,3)))
        self.assertIsNone(amr.improvement_problem(pair(10,6,1),pair(10,4,1)))

    def test_improvement_problem(self):
        def rule(weights, quality="PI", degree=8, domain="square"):
            return {"domain": domain, "degree": degree, "quality": quality,
                    "nodes": [[0.0, 0.0, w] for w in weights]}
        old = rule([0.25, 0.25, 0.25, 0.25])
        self.assertIsNone(amr.improvement_problem(old, rule([0.5, 0.5])))
        self.assertIsNone(amr.improvement_problem(rule([0.4, 0.6]), rule([0.5, 0.5])))
        self.assertIn("not smaller", amr.improvement_problem(old, rule([0.25, 0.25, 0.25, 0.25])))
        self.assertIn("not smaller", amr.improvement_problem(old, rule([0.1, 0.4, 0.25, 0.25])))
        self.assertIn("more nodes", amr.improvement_problem(rule([0.5, 0.5]), old))
        self.assertIn("quality", amr.improvement_problem(old, rule([0.5, 0.5], quality="PO")))
        self.assertIn("degree", amr.improvement_problem(old, rule([0.5, 0.5], degree=7)))

    def test_file_problems_modified_rule_compared_with_main(self):
        path = "rules/atlas/asym/PI/square/CA-C2-08-16-PI-MPC"
        files = [
            {"filename": path + ".json", "status": "modified", "sha": "newblob"},
            {"filename": path + ".proof", "status": "modified", "sha": "proofblob"},
        ]
        old = {"domain": "square", "degree": 8, "quality": "PI", "nodes": [[0, 0, 0.4], [1, 1, 0.6]]}
        better = {"domain": "square", "degree": 8, "quality": "PI", "nodes": [[0, 0, 0.5], [1, 1, 0.5]]}
        with mock.patch.object(amr, "read_main_rule", return_value=old), \
                mock.patch.object(amr, "read_blob", return_value=better):
            self.assertEqual(amr.file_problems(files, "o/r"), [])
        with mock.patch.object(amr, "read_main_rule", return_value=better), \
                mock.patch.object(amr, "read_blob", return_value=old):
            problems = amr.file_problems(files, "o/r")
            self.assertTrue(any("not better than on main" in p for p in problems))
        self.assertTrue(any("not compared" in p for p in amr.file_problems(files)))
        with mock.patch.object(amr, "read_main_rule", return_value=old), \
                mock.patch.object(amr, "read_blob", return_value=better):
            problems = amr.file_problems(files[:1], "o/r")
            self.assertTrue(any("without .proof" in p for p in problems))

    def test_all_open_merges_only_eligible_prs_in_order(self):
        repo = "jukzi/cubature_atlas"
        pr_ready_1 = _make_pr(859, "sha859")
        pr_ready_2 = _make_pr(860, "sha860")
        pr_code = _make_pr(504, "sha504")
        prs_by_num = {504: pr_code, 859: pr_ready_1, 860: pr_ready_2}

        merged_calls = []

        def fake_gh_api(path, method="GET", fields=None):
            if method == "PUT" and path.endswith("/merge"):
                merged_calls.append((path, fields))
                return {"merged": True}
            if path.startswith(f"repos/{repo}/pulls?state=open&base=main"):
                return [pr_ready_2, pr_code, pr_ready_1]
            if path.startswith(f"repos/{repo}/pulls/") and path.count("/") == 4:
                num = int(path.rsplit("/", 1)[1])
                return prs_by_num[num]
            if path.startswith(f"repos/{repo}/pulls/504/files"):
                return [{"filename": "code/tri_search.py", "status": "modified"}]
            if path.startswith(f"repos/{repo}/pulls/859/files") or path.startswith(f"repos/{repo}/pulls/860/files"):
                return [
                    {"filename": "rules/atlas/asym/PI/cube/rule.json", "status": "added"},
                    {"filename": "rules/atlas/asym/PI/cube/rule.proof", "status": "added"},
                ]
            if "/check-runs" in path:
                return {
                    "check_runs": [
                        {"name": "build", "status": "completed", "conclusion": "success"},
                        {"name": "check", "status": "completed", "conclusion": "success"},
                        {"name": "proofs", "status": "completed", "conclusion": "success"},
                    ]
                }
            if path.endswith("/status"):
                return {"statuses": [], "state": "pending"}
            raise AssertionError(f"unexpected gh_api call: {method} {path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            merged_file = os.path.join(tmpdir, "merged.txt")
            buf = io.StringIO()
            with mock.patch.object(amr, "gh_api", side_effect=fake_gh_api), redirect_stdout(buf):
                rc = amr.main(["--repo", repo, "--all-open", "--merged-file", merged_file])

            self.assertEqual(rc, 0)
            self.assertEqual(
                merged_calls,
                [
                    (f"repos/{repo}/pulls/859/merge", {"merge_method": "rebase", "sha": "sha859"}),
                    (f"repos/{repo}/pulls/860/merge", {"merge_method": "rebase", "sha": "sha860"}),
                ],
            )
            with open(merged_file, encoding="utf-8") as fh:
                self.assertEqual(fh.read().splitlines(), ["859", "860"])
            out = buf.getvalue()
            self.assertIn("#504: not merged", out)
            self.assertIn("#859: merged", out)
            self.assertIn("#860: merged", out)

    def test_all_open_avoids_redundant_pr_and_status_calls(self):
        repo = "jukzi/cubature_atlas"
        pr_pending = _make_pr(901, "sha901")
        seen_paths = []

        def fake_gh_api(path, method="GET", fields=None):
            seen_paths.append((method, path))
            if path.startswith(f"repos/{repo}/pulls?state=open&base=main"):
                return [pr_pending]
            if path.startswith(f"repos/{repo}/pulls/901/files"):
                return [
                    {"filename": "rules/atlas/asym/PI/cube/rule.json", "status": "added"},
                    {"filename": "rules/atlas/asym/PI/cube/rule.proof", "status": "added"},
                ]
            if "/check-runs" in path:
                return {
                    "check_runs": [
                        {"name": "build", "status": "in_progress", "conclusion": None},
                    ]
                }
            raise AssertionError(f"unexpected gh_api call: {method} {path}")

        buf = io.StringIO()
        with mock.patch.object(amr, "gh_api", side_effect=fake_gh_api), redirect_stdout(buf):
            rc = amr.main(["--repo", repo, "--all-open"])

        self.assertEqual(rc, 0)
        self.assertIn("#901: not merged", buf.getvalue())
        self.assertNotIn(("GET", f"repos/{repo}/pulls/901"), seen_paths)
        self.assertFalse(any(p.endswith("/status") for _, p in seen_paths))

    def test_https_api_retries_stale_get_and_raises_on_http_error(self):
        import http.client

        class FakeResp:
            def __init__(self, status, payload):
                self.status = status
                self._payload = payload

            def read(self):
                return self._payload.encode("utf-8")

        class FakeConn:
            def __init__(self, responses):
                self._responses = list(responses)
                self.calls = []
                self.closed = False

            def request(self, method, url, body=None, headers=None):
                self.calls.append((method, url, body, headers))

            def getresponse(self):
                nxt = self._responses.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                return nxt

            def close(self):
                self.closed = True

        stale_conn = FakeConn([http.client.RemoteDisconnected("closed")])
        fresh_conn = FakeConn([
            FakeResp(200, '{"ok": true}'),
            FakeResp(409, '{"message": "merge conflict"}'),
        ])
        conns = [stale_conn, fresh_conn]

        def fake_conn_factory(host, timeout=30):
            return conns.pop(0)

        amr._reset_https_connection()
        try:
            with mock.patch.object(http.client, "HTTPSConnection", side_effect=fake_conn_factory):
                data = amr._https_api("repos/o/r/pulls", "GET", None, "tok")
                self.assertEqual(data, {"ok": True})
                self.assertTrue(stale_conn.closed)
                with self.assertRaises(RuntimeError) as ctx:
                    amr._https_api("repos/o/r/pulls/1/merge", "GET", None, "tok")
                self.assertIn("HTTP 409", str(ctx.exception))
        finally:
            amr._reset_https_connection()


if __name__ == "__main__":
    unittest.main()
