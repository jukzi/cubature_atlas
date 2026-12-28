"""Regression tests for the year-labelled interval storage layout."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_atlas as atlas
import prepare_pr_rules as prep
from rule_paths import (INTERVAL_FOLDERS, domain_directory, family_directories,
                        family_directory, path_identity, relocated_rule_path,
                        rule_files)


class IntervalLayout(unittest.TestCase):
    def test_all_interval_rules_are_discovered_and_proofs_match(self):
        rules = ROOT / "rules"
        families = dict(family_directories(rules))
        paths = [p for p in rule_files(rules) if p.parent.name == "interval"]
        self.assertGreaterEqual(len(paths), 612)
        self.assertEqual(len(paths), len({p.name for p in paths}))
        self.assertEqual({path_identity(p.relative_to(ROOT))[0] for p in paths},
                         set(INTERVAL_FOLDERS))
        for family, slug in INTERVAL_FOLDERS.items():
            self.assertFalse((rules/family/"interval").exists())
            self.assertEqual(domain_directory(rules, family, "interval"),
                             rules/"literature"/"1d"/slug/"interval")
            self.assertTrue((families[family]/"family.json").is_file())
        for path in paths:
            with self.subTest(path=path.name):
                data = json.loads(path.read_text())
                self.assertEqual(data["family"], path_identity(path.relative_to(ROOT))[0])
                self.assertTrue(prep.has_matching_proof(path), path)

    def test_removed_even_degree_equal_weight_rules_have_proven_replacements(self):
        folder = domain_directory(ROOT / "rules", "equal_weights", "interval")
        candidates = [(path, json.loads(path.read_text())) for path in folder.glob("CA-*.json")]
        for degree, old_count in [(16, 27), (20, 39), (50, 204), (100, 784)]:
            with self.subTest(degree=degree):
                old = folder / f"CA-C1-{degree}-{old_count}-PI-EQW.json"
                self.assertFalse(old.exists())
                self.assertFalse(old.with_suffix(".proof").exists())
                self.assertTrue(any(rule["degree"] >= degree+1 and rule["points"] <= old_count
                                    and prep.has_matching_proof(path)
                                    for path, rule in candidates))

    def test_mixed_family_and_links(self):
        rules = ROOT/"rules"
        self.assertEqual(family_directory(rules, "gauss_legendre"), rules/"gauss_legendre")
        self.assertEqual(domain_directory(rules, "gauss_legendre", "triangle"),
                         rules/"gauss_legendre"/"triangle")
        old = "rules/gauss_kronrod/interval/CA-C1-05-3-PI-GK.json"
        new = "rules/literature/1d/gauss_kronrod_1964/interval/CA-C1-05-3-PI-GK.json"
        self.assertEqual(relocated_rule_path(old), new)
        self.assertEqual(path_identity(old), path_identity(new))
        self.assertEqual(prep.canonical_rule_path(new), new)
        rule = {"family": "gauss_kronrod", "domain": "interval", "id": "CA-C1-05-3-PI-GK"}
        self.assertTrue(atlas.rule_url(rule).endswith("/"+new))
        self.assertEqual(prep.family_role(ROOT/new), "literature")
        with self.assertRaises(ValueError):
            prep.canonical_rule_path("rules/literature/1d/no_such_family/interval/CA-A.json")
