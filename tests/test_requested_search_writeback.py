"""The privileged writeback needs only Git trees and requested metadata."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAMILY = "rules/atlas/sym/interpolation"
DOMAIN = FAMILY + "/triangle"
LEDGER = DOMAIN + "/search.jsonl"
RULE = DOMAIN + "/CA-T2-03-10-PI-SINTP.json"

def git(root, *args, data=None):
    return subprocess.check_output(["git", "-C", str(root), *args], input=data, stderr=subprocess.PIPE).decode().strip()


class RequestedSearchWritebackTests(unittest.TestCase):
    def test_partial_fetch_keeps_exact_tree_and_rejects_existing_rules(self):
        workflow = (ROOT / ".github/workflows/requested-search.yml").read_text()
        block = workflow.split("      - name: Validate artifact and build commit using a bare Git index", 1)[1]
        self.assertIn("fetch --no-tags --depth=1 --filter=blob:none", block)
        script = textwrap.dedent(block.split("python - <<'PY'\n", 1)[1].split("\n          PY", 1)[0])
        with tempfile.TemporaryDirectory() as temp:
            top = Path(temp)
            source = top / "source"
            source.mkdir()
            git(source, "init", "-q", "-b", "main")
            git(source, "config", "user.name", "Test")
            git(source, "config", "user.email", "test@example.invalid")
            (source / DOMAIN).mkdir(parents=True)
            (source / FAMILY / "family.json").write_text('{"id":"symmetric_interpolation"}')
            (source / "unused.bin").write_bytes(os.urandom(65536))
            (source / LEDGER).write_text("")
            git(source, "add", ".")
            git(source, "commit", "-qm", "base")
            base = git(source, "rev-parse", "HEAD")
            git(source, "switch", "-qc", "request")
            (source / LEDGER).write_text('{"degree":3,"status":"requested"}\n')
            git(source, "add", ".")
            git(source, "commit", "-qm", "request")
            head = git(source, "rev-parse", "HEAD")
            remote = top / "remote.git"
            git(top, "clone", "-q", "--bare", str(source), str(remote))
            git(remote, "config", "uploadpack.allowFilter", "true")
            git(remote, "config", "uploadpack.allowAnySHA1InWant", "true")
            output = top / "output.txt"
            archive = top / "requested-search-download" / "search-updates.tar"
            archive.parent.mkdir()
            ledger_bytes = b'{"degree":3,"status":"searched","result":["CA-T2-03-10-PI-SINTP.json"]}\n'
            rule_bytes = json.dumps(dict(id=Path(RULE).stem, family="symmetric_interpolation", domain="triangle")).encode()
            with tarfile.open(archive, "w") as tar:
                for name, body in (("manifest.json", json.dumps({"files":[LEDGER,RULE]}).encode()),
                                   ("files/" + LEDGER, ledger_bytes), ("files/" + RULE, rule_bytes)):
                    member = tarfile.TarInfo(name)
                    member.size = len(body)
                    tar.addfile(member, io.BytesIO(body))
            trees = []
            commits = []
            for partial in (False, True):
                repo = top / ("partial.git" if partial else "full.git")
                repo.mkdir()
                git(repo, "init", "--bare", "-q")
                git(repo, "config", "user.name", "Test")
                git(repo, "config", "user.email", "test@example.invalid")
                git(repo, "remote", "add", "origin", remote.as_uri())
                args = ["fetch", "--no-tags", "--depth=1"]
                if partial:
                    args.append("--filter=blob:none")
                git(repo, *args, "origin", "refs/heads/request:refs/heads/candidate-head",
                    base + ":refs/heads/event-base", "refs/heads/main:refs/heads/current-base")
                git(repo, "read-tree", head)
                output.write_text("")
                env = dict(os.environ, HEAD_SHA=head, BASE_SHA=base, RUNNER_TEMP=temp,
                           GITHUB_OUTPUT=str(output), GITHUB_RUN_ID="42")
                subprocess.run([sys.executable, "-c", script], cwd=repo, env=env, check=True, capture_output=True)
                commit = dict(line.split("=", 1) for line in output.read_text().splitlines())["commit"]
                self.assertEqual(git(repo, "rev-parse", commit + "^"), head)
                trees.append(git(repo, "rev-parse", commit + "^{tree}"))
                commits.append(commit)
                # The exact same candidate must be rejected if it already exists on main.
                git(repo, "update-ref", "refs/heads/current-base", commit)
                git(repo, "read-tree", head)
                rejected = subprocess.run([sys.executable, "-c", script], cwd=repo, env=env, capture_output=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(b"may not overwrite existing rules", rejected.stderr)
                if partial:
                    git(repo, "push", "origin", commit + ":refs/heads/request")
            self.assertEqual(trees[0], trees[1])
            self.assertEqual(git(remote, "rev-parse", "refs/heads/request^{tree}"), trees[0])
            self.assertEqual(git(remote, "show", "refs/heads/request:" + LEDGER), ledger_bytes.decode().strip())
            self.assertEqual(git(remote, "show", "refs/heads/request:" + RULE), rule_bytes.decode())
            git(remote, "fsck", "--full")


if __name__ == "__main__":
    unittest.main()
