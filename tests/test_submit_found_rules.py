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
        target = self.root / "rules/atlas/sym/recursive_collocated/cube/CA-C3-03-27-PI-SBR.json"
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

    def square_rule(self, degree, count, *, symmetric):
        family = "minimal_fully_symmetric" if symmetric else "minimal_pointcount_for_degree_n_PI"
        directory = "sym/PI" if symmetric else "asym/PI"
        tag = "MSYM" if symmetric else "MPC"
        ident = f"CA-C2-{degree:02d}-{count}-PI-{tag}"
        path = f"rules/atlas/{directory}/square/{ident}.json"
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"id": ident, "family": family, "domain": "square",
                                 "points": count, "nodes": [[0, 0, 4/count]] * count,
                                 "origin": "found", "degree": degree}))
        return path

    def test_grouped_batches_by_default(self):
        triangle = [self.rule(n, n+1) for n in range(3, 15)]
        # Multiple families of one domain must share the same 10-rule cap.
        square = [self.square_rule(n, n+1, symmetric=n % 2 == 0) for n in range(3, 16)]
        paths = triangle + square
        for i, path in enumerate(paths):
            os.utime(self.root / path, ns=((i+1)*1000000000,)*2)
        before = self.index_bytes()
        raw = {p: (self.root / p).read_bytes() for p in paths}

        preview, _ = self.run_script("--dry-run")
        legacy, _ = self.run_script("--dry-run", "--by-domain")
        self.assertEqual(preview, legacy)
        planned = [[p for p in batch.splitlines()[1:] if submit.RULE.fullmatch(p)]
                   for batch in preview.split("Branch: ")[1:]]
        self.assertEqual([len(batch) for batch in planned], [10, 3, 10, 2])
        self.assertEqual(planned, [square[:10], square[10:], triangle[:10], triangle[10:]])
        self.assertEqual(self.remote_branches(), ["refs/heads/main"])
        self.assertFalse((self.root / ".git/atlas-rule-submissions/receipts.json").exists())
        self.assertEqual(self.index_bytes(), before)

        self.run_script()
        self.assertEqual(sorted(len(p["files"]) for p in self.prs), [2,3,10,10])
        self.assertCountEqual([f for p in self.prs for f in p["files"]], paths)
        for pr, batch in zip(self.prs, planned):
            self.assertCountEqual(pr["files"], batch)
            self.assertEqual(len({submit.rule_key(f)[1] for f in pr["files"]}), 1)
            self.assertLessEqual(len(pr["files"]), submit.MAX_RULES_PER_PR)
            self.assertEqual(pr["branch"], "search-" + Path(batch[-1]).stem)
            commit = git(self.origin, "rev-parse", "refs/heads/" + pr["branch"])
            self.assertEqual(git(self.origin, "rev-list", "--parents", "-n", "1", commit).split(),
                             [commit, self.base])
        self.assertEqual(git(self.root, "branch", "--show-current"), "main")
        self.assertEqual(git(self.root, "rev-parse", "HEAD"), self.base)
        self.assertEqual(self.index_bytes(), before)
        self.assertEqual({p: (self.root / p).read_bytes() for p in paths}, raw)
        self.run_script("--by-domain")
        self.assertEqual(len(self.prs), 4)

    def test_grouped_batches_resume_after_second_pr_response_lost(self):
        paths = [self.rule(n, n+1) for n in range(3, 26)]
        for i, path in enumerate(paths):
            os.utime(self.root / path, ns=((i+1)*1000000000,)*2)
        before = self.index_bytes()
        concurrent = []
        self.on_create = lambda: concurrent.append(self.rule(27, 30))
        def interrupt_second(root, *args, data=None):
            if args[:2] == ("pr", "create") and len(self.prs) == 1:
                self.failure = "after_create"
            return self.fake_gh(root, *args, data=data)
        with patch.object(submit, "gh", side_effect=interrupt_second):
            self.run_script(expected=1)
        self.assertEqual([len(pr["files"]) for pr in self.prs], [10, 10])
        receipt = self.root / ".git/atlas-rule-submissions/receipts.json"
        state = json.loads(receipt.read_text())
        self.assertEqual(set(state["submitted"]), set(paths[:10]))
        self.assertEqual(set(state["pending"]["blobs"]), set(paths[10:20]))
        # A dry run cannot resume the pending PR or create a third one.
        self.run_script("--dry-run")
        self.assertEqual(json.loads(receipt.read_text()), state)
        self.assertEqual(len(self.prs), 2)
        self.run_script()
        self.assertEqual([len(pr["files"]) for pr in self.prs], [10, 10, 4])
        self.assertCountEqual([f for p in self.prs for f in p["files"]], paths + concurrent)
        self.assertEqual(self.index_bytes(), before)
        self.assertEqual(git(self.root, "rev-parse", "HEAD"), self.base)
        state = json.loads(receipt.read_text())
        self.assertIsNone(state["pending"])
        self.assertEqual(set(state["submitted"]), set(paths + concurrent))
        self.run_script()
        self.assertEqual(len(self.prs), 3)

    def test_legacy_inflight_batch_resumes_once_without_resplitting(self):
        old_paths = [self.rule(n, n+1) for n in range(3, 16)]
        directory = self.root / ".git/atlas-rule-submissions"
        directory.mkdir()
        state = {"submitted": {}, "pending": None}
        branch = "search-legacy"
        commit, blobs = submit.make_commit(self.root, directory, self.base, branch,
                                            "Legacy search", [submit.snapshot(self.root, p) for p in old_paths])
        git(self.root, "push", "origin", f"{commit}:refs/heads/{branch}")
        state["pending"] = {"branch": branch, "commit": commit, "title": "Legacy search", "blobs": blobs}
        submit.write_state(directory / "receipts.json", state)
        new_paths = [self.rule(n, n+1) for n in range(16, 28)]
        before = self.index_bytes()
        out, _ = self.run_script()
        self.assertIn("Resuming a legacy in-flight submission unchanged", out)
        self.assertEqual(self.prs[0]["branch"], branch)
        self.assertCountEqual(self.prs[0]["files"], old_paths)
        self.assertEqual([len(pr["files"]) for pr in self.prs[1:]], [10, 2])
        self.assertCountEqual([p for pr in self.prs[1:] for p in pr["files"]], new_paths)
        self.assertEqual(git(self.origin, "rev-parse", "refs/heads/" + branch), commit)
        self.assertEqual(self.index_bytes(), before)
        self.run_script()
        self.assertEqual(len(self.prs), 3)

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

    def found_rule(self, domain, code, degree, count, quality="PI", mode="asym", *, suffix="", locked=False):
        family = ("minimal_fully_symmetric" if mode == "sym" and quality == "PI" else
                  ("symmetric_pointcount_for_degree_n_" if mode == "sym" else "minimal_pointcount_for_degree_n_")+quality)
        tag = ("MSYM" if mode == "sym" and quality == "PI" else
               ("SMPC" if mode == "sym" else "MPC") + (quality if quality in ("NI", "NO") else ""))
        identifier = f"CA-{code}-{degree:02d}-{count}-{quality}-{tag}{suffix}"
        path = f"rules/atlas/{mode}/{quality}/{domain}/{identifier}.json"
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        dimension = 4 if domain == "hyperball" else 3 if domain in ("ball", "torus") else 2
        record = dict(id=identifier, family=family, domain=domain, dimension=dimension,
                      degree=degree, points=count, quality=quality, origin="found",
                      status="proposed", symmetry="full" if mode=="sym" else "none",
                      nodes=[[i/count]+[0.]*(dimension-1)+[1/count] for i in range(count)])
        if locked:
            record["locked"] = True
        target.write_text(json.dumps(record), encoding="utf8")
        return path

    @staticmethod
    def checked_fixture(item, root=None):
        # Policy regression for the user's reported counts. Actual numerical
        # acceptance is tested separately with an exact square rule below.
        return json.loads(item.content)

    def test_batch_pr4295_ball_and_pr4298_hyperball_cleanup(self):
        ball = self.found_rule("ball", "B3", 7, 28)
        obsolete = [self.found_rule("ball", "B3", 7, 29, q) for q in ("NI", "NO", "PI")]
        # A smaller asymmetric PI is not a symmetric NI/NO substitute.
        sym = [self.found_rule("ball", "B3", 7, 29, q, "sym") for q in ("NI", "NO")]
        hyperball = self.found_rule("hyperball", "B4", 10, 214, "PO")
        obsolete += [self.found_rule("hyperball", "B4", 10, n, "PO") for n in range(215,224)]
        equal_count = self.found_rule("hyperball", "B4", 10, 214, "PO", suffix="-a")
        before = self.index_bytes()
        with patch.object(submit, "checked_local", side_effect=self.checked_fixture):
            preview, _ = self.run_script("--dry-run")
            self.assertIn("Would remove stale", preview)
            self.assertTrue(all((self.root/p).exists() for p in obsolete))
            self.assertEqual(self.prs, [])
            out, _ = self.run_script()
        self.assertIn(f"removed {len(obsolete)} stale local rules", out)
        self.assertTrue(all(not (self.root/p).exists() for p in obsolete))
        self.assertCountEqual([p for pr in self.prs for p in pr["files"]], [ball, *sym, hyperball, equal_count])
        self.assertEqual(self.index_bytes(), before)
        recovered = list((self.root/".git/atlas-rule-submissions/stale-rules").glob("*/path.txt"))
        self.assertCountEqual([p.read_text().strip() for p in recovered], obsolete)

    def test_torus_pr4307_uses_smaller_po_instead_of_no(self):
        keep=[self.found_rule("torus","Q3",6,22,"PO"),
              self.found_rule("torus","Q3",7,28,"PO")]
        outdated=[self.found_rule("torus","Q3",6,n,"PO") for n in (23,24)]
        outdated += [self.found_rule("torus","Q3",7,29,q) for q in ("PO","NO")]
        # NO from the independent symmetric family is not replaced by a
        # smaller asymmetric PO rule.
        sym=self.found_rule("torus","Q3",7,29,"NO","sym")
        with patch.object(submit,"checked_local",side_effect=self.checked_fixture):
            self.run_script()
        self.assertTrue(all(not (self.root/p).exists() for p in outdated))
        self.assertCountEqual([p for pr in self.prs for p in pr["files"]], [*keep,sym])

    def test_proven_main_exact_degree_dominance_and_protected_paths(self):
        winner = self.found_rule("ball", "B3", 7, 28)
        record = json.loads((self.root/winner).read_text())
        record["status"] = "proven"
        (self.root/winner).write_text(json.dumps(record))
        proof = (self.root/winner).with_suffix(".proof")
        proof.write_text(json.dumps(dict(id=record["id"], quality="PI",
            sha=submit.rule_checksum((self.root/winner).read_bytes()), ok_stored=True,
            ok_exist=True, exist={"quality_proved":"PI"})))
        git(self.root,"add",winner,proof.relative_to(self.root).as_posix())
        git(self.root,"commit","-m","proven point-saving baseline")
        git(self.root,"push","origin","main")
        stale = self.found_rule("ball","B3",7,29,"NI")
        staged = self.found_rule("ball","B3",7,30,"NI")
        git(self.root,"add",staged)
        already_open = self.found_rule("ball","B3",7,31,"NO")
        self.prs.append(dict(branch="manual",number=1,url="https://github.com/test/atlas/pull/1",files=[already_open],open=True))
        locked = self.found_rule("ball","B3",7,32,"PI",locked=True)
        original = self.index_bytes()
        self.run_script()
        self.assertFalse((self.root/stale).exists())
        for path in (winner,staged,already_open,locked):
            self.assertTrue((self.root/path).exists(), path)
        self.assertEqual(self.index_bytes(), original)
        self.assertEqual(len(self.prs), 1)

    def test_exact_local_winner_uses_stock_numerical_check(self):
        # Two exact linear square rules, with the smaller true centroid
        # support. This tests the real user entry point without mocking
        # local validation (GitHub creation itself is simulated as usual).
        a = self.found_rule("square","C2",1,1)
        b = self.found_rule("square","C2",1,2)
        for path, nodes in ((a,[[0.,0.,4.]]),(b,[[-.5,0.,2.],[.5,0.,2.]])):
            record=json.loads((self.root/path).read_text())
            record["nodes"]=nodes
            (self.root/path).write_text(json.dumps(record))
        self.assertIsNotNone(submit.checked_local(submit.snapshot(self.root,a)))
        self.run_script()
        self.assertEqual(self.prs[0]["files"],[a])
        self.assertFalse((self.root/b).exists())
        self.assertTrue((self.root/a).exists())

    def test_invalid_or_mismatched_local_count_does_not_remove_other_rule(self):
        a = self.found_rule("square","C2",1,1)
        b = self.found_rule("square","C2",1,2)
        record=json.loads((self.root/a).read_text())
        record["nodes"]=[[0.,0.,.01]]  # wrong zeroth moment
        (self.root/a).write_text(json.dumps(record))
        self.assertIsNone(submit.checked_local(submit.snapshot(self.root,a)))
        self.run_script()
        self.assertTrue((self.root/b).exists())
        bad = self.found_rule("square","C2",2,3)
        record=json.loads((self.root/bad).read_text())
        record["points"]=1
        record["nodes"]=record["nodes"][:1]
        (self.root/bad).write_text(json.dumps(record))
        self.assertIsNone(submit.snapshot(self.root,bad))

    def test_concurrent_replacement_is_restored_not_deleted(self):
        winner=self.found_rule("ball","B3",7,28)
        stale=self.found_rule("ball","B3",7,29)
        replacement=json.loads((self.root/stale).read_text())
        replacement["revision"]="concurrent writer"
        raw=json.dumps(replacement).encode()
        rename=os.replace
        def racing_replace(src,dst):
            if Path(src)==self.root/stale and "stale-rules" in str(dst):
                (self.root/stale).write_bytes(raw)
            return rename(src,dst)
        with patch.object(submit,"checked_local",side_effect=self.checked_fixture),                 patch.object(submit.os,"replace",side_effect=racing_replace):
            self.run_script()
        self.assertEqual((self.root/stale).read_bytes(),raw)
        self.assertTrue((self.root/winner).exists())
        self.assertEqual(self.prs[0]["files"],[winner])

    def test_tracked_edit_is_retained_and_unsubmitted(self):
        old = self.found_rule("ball","B3",7,29)
        git(self.root,"add",old)
        git(self.root,"commit","-m","tracked rule")
        git(self.root,"push","origin","main")
        record=json.loads((self.root/old).read_text())
        record["revision"]="intentional edit"
        (self.root/old).write_text(json.dumps(record))
        winner=self.found_rule("ball","B3",7,28)
        raw=(self.root/old).read_bytes()
        index=self.index_bytes()
        with patch.object(submit,"checked_local",side_effect=self.checked_fixture):
            self.run_script("--include-modified")
        self.assertEqual((self.root/old).read_bytes(),raw)
        self.assertEqual(self.index_bytes(),index)
        self.assertEqual(self.prs[0]["files"],[winner])

    def test_captured_local_winner_change_prevents_cleanup(self):
        winner=self.found_rule("ball","B3",7,28)
        stale=self.found_rule("ball","B3",7,29)
        before=(self.root/stale).read_bytes()
        rename=os.replace
        def racing_replace(src,dst):
            if Path(src)==self.root/stale and "stale-rules" in str(dst):
                replacement=json.loads((self.root/winner).read_text())
                replacement["revision"]="changed winner"
                (self.root/winner).write_text(json.dumps(replacement))
            return rename(src,dst)
        with patch.object(submit,"checked_local",side_effect=self.checked_fixture),                 patch.object(submit.os,"replace",side_effect=racing_replace):
            self.run_script()
        self.assertEqual((self.root/stale).read_bytes(),before)
        self.assertEqual(self.prs[0]["files"],[winner])

    def test_embedded_local_dominance_uses_union_count(self):
        # Upper node count alone is not the cost of a partially embedded pair.
        def pair(n, extra):
            path=f"rules/atlas/asym/embedded/disk/CA-B2-07-{n}-PI-EMB.json"
            rule={"embedding":{"status":"found","extra_nodes":[[0.,0.,0.]]*extra},"points":n}
            return submit.Snapshot(path,json.dumps(rule).encode(),1),rule
        a,ar=pair(30,8)
        b,br=pair(32,2)
        c,cr=pair(31,5)
        catalog=submit.LocalCatalog([a,b,c])
        with patch.object(submit,"checked_local",side_effect=lambda i, root=None: json.loads(i.content)):
            self.assertEqual(catalog.winner(a,ar),b)
            self.assertEqual(catalog.winner(c,cr),b)
            self.assertIsNone(catalog.winner(b,br))

    def test_origin_parsing(self):
        for url in ("https://github.com/test/atlas.git", "git@github.com:test/atlas.git",
                    "ssh://git@github.com/test/atlas.git", "https://github.com/test/atlas"):
            with patch.object(submit, "git", return_value=subprocess.CompletedProcess([], 0, url.encode(), b"")):
                self.assertEqual(submit.repository_name(self.root, None), "test/atlas")


if __name__ == "__main__":
    unittest.main()
