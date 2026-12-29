"""Preserve domain IDs and proof hashes across the physical S³ directory rename."""
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import prepare_pr_rules as prep
from rule_paths import (domain_directory, domain_directories, domain_rule_files,
                        equivalent_rule_paths, family_directory, path_identity,
                        rule_destination, relocated_rule_path)


class HypersphereLayout(unittest.TestCase):
    def test_existing_rules_and_proofs(self):
        rules = ROOT / "rules"
        paths = domain_rule_files(rules, "sphere3")
        self.assertGreaterEqual(len(paths), 8)
        self.assertEqual(len(paths), len(set(paths)))
        proven = 0
        for p in paths:
            rel = p.relative_to(ROOT).as_posix()
            data = json.loads(p.read_text())
            self.assertIn("hypersphere", p.parts)
            self.assertEqual(path_identity(rel)[:2], (data["family"], "sphere3"))
            self.assertEqual(data["domain"], "sphere3")
            self.assertEqual(rule_destination(rules, data), p.parent)
            if data.get("status") == "proven":
                self.assertTrue(prep.has_matching_proof(p))
                proven += 1
            old = rel.replace("/hypersphere/", "/sphere3/")
            self.assertEqual(path_identity(old), path_identity(rel))
            self.assertIn(rel, equivalent_rule_paths(old))
            self.assertIn(old, equivalent_rule_paths(rel))
            self.assertEqual(relocated_rule_path(old), rel)
        self.assertGreaterEqual(proven, 8)

    def test_future_atlas_and_legacy_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            rules = Path(tmp) / "rules"
            own = rules / "atlas/asym/PI"
            old = own / "sphere3"
            new = own / "hypersphere"
            own.mkdir(parents=True)
            (own / "family.json").write_text("{}")
            family = "minimal_pointcount_for_degree_n_PI"
            self.assertEqual(domain_directory(rules, family, "sphere3"), new)
            name = "CA-S3-01-2-PI-MPC.json"
            old.mkdir()
            (old / name).write_text("{}")
            self.assertEqual(domain_directories(rules, family), [("sphere3", old)])
            new.mkdir()
            (new / name).write_text("{}")
            self.assertEqual(domain_directories(rules, family), [("sphere3", new)])
            self.assertEqual(domain_rule_files(rules, "sphere3"), [new / name])
            self.assertEqual(path_identity("rules/atlas/asym/PI/hypersphere/" + name),
                             (family, "sphere3", name))
            self.assertEqual(path_identity("rules/atlas/asym/PI/sphere3/" + name),
                             (family, "sphere3", name))

    def test_submit_batches_use_logical_domain(self):
        from submit_found_rules import Snapshot, rule_key, submission_batches
        old = "rules/atlas/asym/PI/sphere3/CA-S3-03-8-PI-MPC.json"
        new = "rules/atlas/asym/PI/hypersphere/CA-S3-05-22-PI-MPC.json"
        other = "rules/atlas/asym/PI/tesseract/CA-C4-03-8-PI-MPC.json"
        self.assertEqual(rule_key(old)[1], "sphere3")
        self.assertEqual(rule_key(new)[1], "sphere3")
        batches = list(submission_batches([Snapshot(old,b"{}",1),
                                           Snapshot(new,b"{}",2),
                                           Snapshot(other,b"{}",3)]))
        self.assertEqual({frozenset(s.path for s in batch) for batch in batches},
                         {frozenset((old,new)), frozenset((other,))})


if __name__ == "__main__":
    unittest.main()
