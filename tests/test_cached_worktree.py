"""Integration tests for the CI Git object cache, using local Git repositories."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ACTION = Path(__file__).resolve().parents[1] / ".github/actions/cached-worktree/materialize.sh"


class CachedWorktreeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.origin = self.root / "origin"
        self.origin.mkdir()
        self.git(self.origin, "init", "-q")
        self.git(self.origin, "config", "user.email", "test@example.com")
        self.git(self.origin, "config", "user.name", "Test")
        self.git(self.origin, "config", "uploadpack.allowFilter", "true")
        (self.origin / "tools").mkdir()
        (self.origin / "tools/check.py").write_text("# check\n")
        (self.origin / "rules").mkdir()
        (self.origin / "rules/unchanged.json").write_text('{"nodes":[1]}')
        (self.origin / "rules/updated.json").write_text('{"nodes":[2]}')
        self.git(self.origin, "add", ".")
        self.git(self.origin, "commit", "-qm", "base")
        self.base = self.git(self.origin, "rev-parse", "HEAD").strip()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        subprocess.run(["git", "pack-objects", "--revs", str(self.cache / "pack")],
                       cwd=self.origin, input="HEAD\n", text=True, check=True,
                       stdout=subprocess.DEVNULL)
        (self.origin / "rules/updated.json").write_text('{"nodes":[3]}')
        (self.origin / "rules/new.json").write_text('{"nodes":[4]}')
        self.git(self.origin, "add", ".")
        self.git(self.origin, "commit", "-qm", "new rule")
        self.head = self.git(self.origin, "rev-parse", "HEAD").strip()

    def git(self, cwd, *args):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True,
                                       stderr=subprocess.STDOUT)

    def sparse(self, name):
        repo = self.root / name
        subprocess.check_call(
            ["git", "clone", "-q", "--no-checkout", "--depth=2", "--filter=blob:none",
             self.origin.as_uri(), str(repo)])
        self.git(repo, "sparse-checkout", "set", "tools")
        self.git(repo, "checkout", "-q", "--detach", self.head)
        self.assertFalse((repo / "rules").exists())
        return repo

    def assert_full(self, repo):
        self.assertEqual(self.git(repo, "rev-parse", "HEAD").strip(), self.head)
        self.assertEqual(self.git(repo, "rev-parse", "HEAD^1").strip(), self.base)
        self.assertEqual((repo / "rules/unchanged.json").read_text(), '{"nodes":[1]}')
        self.assertEqual((repo / "rules/updated.json").read_text(), '{"nodes":[3]}')
        self.assertEqual((repo / "rules/new.json").read_text(), '{"nodes":[4]}')
        self.assertEqual(self.git(repo, "status", "--porcelain"), "")

    def test_warm_cache_only_content_addressed_packs(self):
        repo = self.sparse("warm")
        (self.cache / "config").write_text("not a git config")
        (self.cache / "pack-credentials.pack").write_text("ignored")
        subprocess.check_call(["bash", ACTION, self.cache], cwd=repo)
        self.assert_full(repo)
        self.assertFalse((repo / ".git/objects/pack/pack-credentials.pack").exists())

    def test_cold_cache_fetches_correct_tree(self):
        repo = self.sparse("cold")
        subprocess.check_call(["bash", ACTION, self.root / "missing-cache"], cwd=repo)
        self.assert_full(repo)


if __name__ == "__main__":
    unittest.main()
