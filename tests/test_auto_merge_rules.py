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
    def test_file_problems_valid_rule_and_proof(self):
        files = [
            {"filename": "rules/minimal_pointcount_for_degree_n_PI/cube/CA-C3-49-5363-PI-MPC.json", "status": "added"},
            {"filename": "rules/minimal_pointcount_for_degree_n_PI/cube/CA-C3-49-5363-PI-MPC.proof", "status": "added"},
        ]
        self.assertEqual(amr.file_problems(files), [])

    def test_file_problems_rejects_non_rule_file(self):
        files = [
            {"filename": "rules/minimal_pointcount_for_degree_n_PI/cube/CA-C3-49-5363-PI-MPC.json", "status": "added"},
            {"filename": "rules/minimal_pointcount_for_degree_n_PI/cube/CA-C3-49-5363-PI-MPC.proof", "status": "added"},
            {"filename": "tools/auto_merge_rules.py", "status": "modified"},
        ]
        problems = amr.file_problems(files)
        self.assertIn("not a rule file: tools/auto_merge_rules.py", problems)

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
                    {"filename": "rules/minimal_pointcount_for_degree_n_PI/cube/rule.json", "status": "added"},
                    {"filename": "rules/minimal_pointcount_for_degree_n_PI/cube/rule.proof", "status": "added"},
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


if __name__ == "__main__":
    unittest.main()
