"""The temporary literature index keeps migration aliases and refresh semantics."""
from pathlib import Path
import tempfile
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from rule_paths import domain_rule_files, rule_files
from search_plan import inventory


class CatalogSnapshotTests(unittest.TestCase):
    def test_split_family_and_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rules = root / "rules"
            home = rules / "literature/2d/square/sym/example_2026"
            mixed = rules / "literature/2d/square/asym/example_2026"
            stale = rules / "example_2026/square"
            for folder in (home, mixed, stale):
                folder.mkdir(parents=True)
            (home / "family.json").write_text('{"id":"example_2026","role":"literature"}')
            (stale.parent / "family.json").write_text('{"id":"example_2026","role":"literature"}')
            first = home / "CA-C2-03-4-PI-EX.json"
            second = mixed / "CA-C2-05-8-PI-EX.json"
            old = stale / "CA-C2-01-1-PI-EX.json"
            for path in (first, old):
                path.write_text("{}")
            self.assertEqual(domain_rule_files(rules, "square"), [first])
            catalog, _ = inventory(root)
            self.assertEqual({r.path for r in catalog["example_2026", "square"]}, {first})
            # A newly published rule and its sidecar must be visible next call.
            second.write_text("{}")
            second.with_suffix(".proof").write_text("{}")
            self.assertEqual(set(domain_rule_files(rules, "square")), {first, second})
            catalog, _ = inventory(root)
            self.assertEqual({(r.path, r.proof_exists) for r in catalog["example_2026", "square"]},
                             {(first, False), (second, True)})
            first.unlink()
            self.assertEqual(domain_rule_files(rules, "square"), [second])
            self.assertEqual(list(rule_files(rules)), [second])
            self.assertEqual(list(rule_files(rules, suffix=".proof")), [second.with_suffix(".proof")])
            self.assertTrue(old.exists())
