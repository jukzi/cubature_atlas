"""Integration tests for the CI sparse pending-proof checkout."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HELPER = Path(__file__).resolve().parents[1] / "tools" / "checkout_pending.py"


class CheckoutPendingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.write("tools/helper.py", "# fixture")
        self.write("rules/family/domain/unchanged.json", "{}")
        self.write("rules/family/domain/changed.json", "{}")
        self.write("rules/family/domain/changed.proof", "{}")
        self.write("rules/family/domain/deleted.json", "{}")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True,
                                       stderr=subprocess.STDOUT)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def commit_sparse(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "changed")
        self.git("sparse-checkout", "set", "--no-cone", "/tools/")
        subprocess.check_call([sys.executable, HELPER, "--base", self.base], cwd=self.root)

    def test_only_changed_json_and_matching_proof(self):
        self.write("rules/family/domain/changed.json", '{"points": 1}')
        self.write("rules/family/domain/new[1].json", '{"points": 1}')
        self.write("rules/family/domain/new1.json", '{"points": 1}')
        # A pattern metacharacter must not inadvertently include an unchanged file.
        self.write("rules/family/domain/new[1].proof", "{}")
        (self.root / "rules/family/domain/deleted.json").unlink()
        self.commit_sparse()
        for name in ("changed.json", "changed.proof", "new[1].json", "new[1].proof", "new1.json"):
            self.assertTrue((self.root / "rules/family/domain" / name).is_file())
        self.assertFalse((self.root / "rules/family/domain/unchanged.json").exists())
        self.assertFalse((self.root / "rules/family/domain/deleted.json").exists())
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.git("sparse-checkout", "disable")
        self.assertTrue((self.root / "rules/family/domain/unchanged.json").is_file())
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_copy_materializes_full_checkout(self):
        self.write("rules/family/domain/changed.json", json.dumps({"copied_from": "old/path.json"}))
        self.commit_sparse()
        self.assertTrue((self.root / "rules/family/domain/unchanged.json").is_file())

    def test_sparse_artifact_update_preserves_unrelated_tree(self):
        self.git("sparse-checkout", "set", "--no-cone", "/tools/")
        patterns = ["/rules/family/domain/changed.json",
                    "/rules/family/domain/new.proof"]
        subprocess.run(["git", "sparse-checkout", "add", "--stdin"],
                       cwd=self.root, input="\n".join(patterns) + "\n",
                       text=True, check=True)
        self.write("rules/family/domain/changed.json", '{"points": 1}')
        self.write("rules/family/domain/new.proof", "{}")
        self.git("add", "rules")
        self.assertEqual(self.git("diff", "--cached", "--name-only").splitlines(),
                         ["rules/family/domain/changed.json",
                          "rules/family/domain/new.proof"])
        self.assertFalse((self.root / "rules/family/domain/unchanged.json").exists())
        self.git("commit", "-qm", "artifact update")
        self.assertEqual(self.git("show", "HEAD:rules/family/domain/unchanged.json"), "{}")

    def test_no_changed_rules_keeps_sparse(self):
        self.write("tools/helper.py", "# changed")
        self.commit_sparse()
        self.assertFalse((self.root / "rules/family/domain/changed.json").exists())


if __name__ == "__main__":
    unittest.main()
