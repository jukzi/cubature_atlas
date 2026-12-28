"""Real local Git repositories, but a simulated GitHub PR API (no network)."""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import submit_found_rules as submit


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], stderr=subprocess.PIPE).decode().strip()


@contextmanager
def chdir(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class SubmitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkout"
        self.origin = Path(temp.name) / "origin.git"
        self.root.mkdir()
        self.origin.mkdir()
        git(self.origin, "init", "--bare")
        git(self.root, "init", "-b", "main")
        git(self.root, "config", "user.name", "Rule submission test")
        git(self.root, "config", "user.email", "test@example.invalid")
        git(self.root, "remote", "add", "origin", str(self.origin))
        self.base_rule = self.rule(1, 1)
        (self.root / "other.txt").write_text("baseline", encoding="utf-8")
        git(self.root, "add", ".")
        git(self.root, "commit", "-m", "baseline")
        git(self.root, "push", "origin", "main")
        self.base = git(self.root, "rev-parse", "HEAD")
        self.prs = []
        self.failure = None
        self.on_create = None
        self.calls = []
        self.patch = patch.object(submit, "gh", side_effect=self.fake_gh)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def rule(self, degree, count, *, origin="found", revision=None):
        ident = f"CA-T2-{degree:02d}-{count}-PI-MPC"
        family = "minimal_pointcount_for_degree_n_PI"
        path = f"rules/{family}/triangle/{ident}.json"
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        record = {"id": ident, "family": family, "domain": "triangle", "points": count,
                  "degree": degree, "origin": origin, "status": "proposed",
                  "nodes": [[0.33, 0.33, 0.5 / count]] * count}
        if revision is not None:
            record["revision"] = revision
        p.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def fake_gh(self, root, *args, data=None):
        self.calls.append(args)
        if args[:2] == ("pr", "list"):
            if "--head" in args:
                branch = args[args.index("--head") + 1]
                return json.dumps([{"url": pr["url"], "headRefName": branch} for pr in self.prs
                                   if pr["branch"] == branch])
            return json.dumps([{"number": pr["number"]} for pr in self.prs if pr["open"]])
        if args[0] == "api":
            number = int(args[args.index("--paginate") + 1].split("/")[4])
            return "\n".join(next(pr["files"] for pr in self.prs if pr["number"] == number))
        if args[:2] == ("pr", "create"):
            self.assertIn("--body-file", args)
            self.assertTrue(data)
            branch = args[args.index("--head") + 1]
            commit = git(self.origin, "rev-parse", "refs/heads/" + branch)
            paths = git(self.origin, "diff-tree", "-r", "--no-commit-id", "--name-only", commit).splitlines()
            number = len(self.prs) + 1
            url = f"https://github.com/test/atlas/pull/{number}"
            if self.failure != "before_create":
                self.prs.append(dict(branch=branch, number=number, url=url, files=paths, open=True))
            if self.on_create:
                self.on_create()
                self.on_create = None
            if self.failure:
                self.failure = None
                raise submit.SubmissionError("simulated interrupted GitHub response")
            return url
        raise AssertionError(args)

    def run_script(self, *args, expected=0):
        with chdir(self.root), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            rc = submit.main(["--repo", "test/atlas", *args])
        self.assertEqual(rc, expected, out.getvalue() + err.getvalue())
        return out.getvalue(), err.getvalue()

    def index_bytes(self):
        return (self.root / ".git/index").read_bytes()

    def remote_branches(self):
        return git(self.origin, "for-each-ref", "--format=%(refname)", "refs/heads").splitlines()

    def test_two_submissions_leave_worktree_head_and_real_index_untouched(self):
        git(self.root, "branch", "search")
        git(self.root, "push", "origin", "search")
        a = self.rule(3, 4)
        b = self.rule(5, 7)
        os.utime(self.root / a, ns=(1000000000, 1000000000))
        os.utime(self.root / b, ns=(2000000000, 2000000000))
        # Unrelated staged edit, unstaged edit of a tracked rule, and proof.
        (self.root / "other.txt").write_text("unrelated staged change", encoding="utf-8")
        git(self.root, "add", "other.txt")
        self.rule(1, 1, revision="dirty")
        (self.root / a).with_suffix(".proof").write_text("proof", encoding="utf-8")
        # A newly found rule may already be staged by the user; submit it
        # without touching that staging state either.
        git(self.root, "add", a)
        raw = {p: (self.root / p).read_bytes() for p in (a, b)}
        idx = self.index_bytes()
        new_path = []
        # A concurrent worker writes another rule while the first PR is sent.
        self.on_create = lambda: new_path.append(self.rule(7, 11))
        self.run_script()
        self.assertEqual(git(self.root, "branch", "--show-current"), "main")
        self.assertEqual(git(self.root, "rev-parse", "HEAD"), self.base)
        self.assertEqual(self.index_bytes(), idx)
        for p in raw:
            self.assertEqual((self.root / p).read_bytes(), raw[p])
            self.assertEqual(subprocess.check_output(
                ["git", "-C", str(self.origin), "show", f"refs/heads/{self.prs[0]['branch']}:{p}"]), raw[p])
        self.assertEqual(self.prs[0]["branch"], "search-CA-T2-05-7-PI-MPC")
        self.assertCountEqual(self.prs[0]["files"], [a, b])
        # Closed/merged or not, the local uncommitted copies are not repushed.
        self.prs[0]["open"] = False
        self.run_script()
        self.assertEqual(len(self.prs), 2)
        self.assertEqual(self.prs[1]["files"], new_path)
        self.assertEqual(self.index_bytes(), idx)
        self.run_script()
        self.assertEqual(len(self.prs), 2)

    def test_retry_after_pr_response_lost(self):
        path = self.rule(3, 4)
        self.failure = "after_create"
        self.run_script(expected=1)
        self.assertEqual(len(self.prs), 1)
        self.assertTrue((self.root / path).exists())
        self.run_script()
        self.assertEqual(len(self.prs), 1)
        self.assertEqual(len(self.remote_branches()), 2)
        receipt = json.loads((self.root / ".git/atlas-rule-submissions/receipts.json").read_text())
        self.assertIsNone(receipt["pending"])
        self.assertIn(path, receipt["submitted"])

    def test_retry_after_push_but_before_pr_creation(self):
        self.rule(3, 4)
        self.failure = "before_create"
        self.run_script(expected=1)
        self.assertEqual(len(self.prs), 0)
        self.assertEqual(len(self.remote_branches()), 2)
        self.run_script()
        self.assertEqual(len(self.prs), 1)
        self.assertEqual(len(self.remote_branches()), 2)

    def test_dry_run_and_existing_open_pr_files(self):
        a = self.rule(3, 4)
        b = self.rule(5, 7)
        bad = self.rule(7, 11)
        (self.root / bad).write_text('{"id":', encoding="utf-8")
        self.rule(9, 15, origin="literature")
        self.prs.append(dict(branch="manual", number=1, url="https://github.com/test/atlas/pull/1",
                             files=[a], open=True))
        before = self.index_bytes()
        out, err = self.run_script("--dry-run")
        self.assertIn(b, out)
        self.assertIn("already in PR #1", out)
        self.assertIn(bad, err)
        self.assertEqual(len(self.remote_branches()), 1)
        self.assertEqual(self.index_bytes(), before)
        self.run_script()
        self.assertEqual(len(self.prs), 2)
        self.assertEqual(self.prs[-1]["files"], [b])
        self.prs[0]["open"] = False
        self.run_script()
        self.assertEqual(len(self.prs), 2)

    def test_remote_main_and_modified_rule_policy(self):
        path = self.rule(3, 4)
        self.rule(1, 1, revision="locally improved")
        # Simulate CI merging the new path into remote main with different
        # exact decimals while the search working tree retains its old copy.
        with tempfile.TemporaryDirectory() as tmp:
            git(Path(tmp), "clone", "-b", "main", str(self.origin), "other")
            other = Path(tmp) / "other"
            git(other, "config", "user.name", "test")
            git(other, "config", "user.email", "test@example.invalid")
            new = other / path
            new.parent.mkdir(parents=True, exist_ok=True)
            record = json.loads((self.root / path).read_text())
            record["revision"] = "CI normalized"
            new.write_text(json.dumps(record))
            git(other, "add", path)
            git(other, "commit", "-m", "CI proof")
            git(other, "push", "origin", "main")
        self.run_script()
        self.assertEqual(self.prs, [])
        self.run_script("--include-modified")
        self.assertEqual(self.prs[0]["files"], [self.base_rule])

    def test_retired_tensor_and_closed_pr_receipt(self):
        old = self.rule(3, 4)
        good = self.rule(5, 7)
        self.prs.append(dict(branch="search", number=1, url="https://github.com/test/atlas/pull/1",
                             files=[old], open=False))
        target = self.root / "rules/boundary_collocated_recursive/cube/CA-C3-03-27-PI-SBR.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps({"id": target.stem, "family": "boundary_collocated_recursive",
                                      "domain": "cube", "points": 27, "nodes": [[0,0,0,1]]*27,
                                      "method": "3x3x3 tensor-product Gauss-Lobatto rule on [-1, 1]^3",
                                      "origin": "found"}))
        out, _ = self.run_script("--remember-pr", "1")
        self.assertIn("retired Lobatto tensor-product fallback", out)
        self.assertEqual(self.prs[-1]["files"], [good])
        self.assertTrue(target.exists())
        self.run_script()
        self.assertEqual(len(self.prs), 2)

    def test_retired_fully_symmetric_is_not_resubmitted(self):
        target = self.root / "rules/fully_symmetric/square/CA-C2-03-4-PI-SYM.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps({"id": target.stem, "family": "fully_symmetric",
                                      "domain": "square", "points": 4,
                                      "nodes": [[0,0,1]]*4, "origin": "found"}))
        good = self.rule(5, 7)
        out, _ = self.run_script()
        self.assertIn("retired family", out)
        self.assertEqual(self.prs[-1]["files"], [good])
        self.assertTrue(target.exists())

    def test_grouped_batches(self):
        paths = [self.rule(n, n+1) for n in range(3, 14)]
        target = self.root / "rules/minimal_fully_symmetric/square/CA-C2-03-4-PI-MSYM.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps({"id": target.stem, "family": "minimal_fully_symmetric",
                                      "domain": "square", "points": 4,
                                      "nodes": [[0,0,1]]*4, "origin": "found"}))
        self.run_script("--by-domain")
        self.assertEqual(sorted(len(p["files"]) for p in self.prs), [1,1,10])
        self.assertCountEqual([f for p in self.prs for f in p["files"]],
                              paths+[target.relative_to(self.root).as_posix()])
        for pr in self.prs:
            self.assertEqual(len({f.split("/")[2] for f in pr["files"]}), 1)

    def test_proven_higher_degree_dominance(self):
        # Synthetic metadata/proof fixture; theorem concerns the point counts,
        # not these fake node values. Only genuinely certified main records
        # can exclude a local candidate.
        candidate = self.rule(3, 8)
        winner = self.rule(5, 7)
        other = self.rule(7, 12)
        record = json.loads((self.root / winner).read_text())
        record.update(status="proven", symmetry="full", quality="PI")
        (self.root / winner).write_text(json.dumps(record))
        proof_path = (self.root / winner).with_suffix(".proof")
        proof_path.write_text(json.dumps({"id": record["id"], "quality": "PI",
                                          "sha": submit.rule_checksum((self.root / winner).read_bytes()),
                                          "ok_stored": True, "ok_exist": True,
                                          "exist": {"quality_proved": "PI"}}))
        git(self.root, "add", winner, proof_path.relative_to(self.root).as_posix())
        git(self.root, "commit", "-m", "already proven higher degree")
        git(self.root, "push", "origin", "main")
        out, _ = self.run_script()
        self.assertIn("dominated by proven", out)
        self.assertEqual(self.prs[-1]["files"], [other])
        self.assertTrue((self.root / candidate).exists())

    def test_origin_parsing(self):
        for url in ("https://github.com/test/atlas.git", "git@github.com:test/atlas.git",
                    "ssh://git@github.com/test/atlas.git", "https://github.com/test/atlas"):
            with patch.object(submit, "git", return_value=subprocess.CompletedProcess([], 0, url.encode(), b"")):
                self.assertEqual(submit.repository_name(self.root, None), "test/atlas")


if __name__ == "__main__":
    unittest.main()
