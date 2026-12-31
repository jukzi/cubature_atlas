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
    @classmethod
    def setUpClass(cls):
        # The layout tests intentionally cover every published rule, but many
        # of those rules occur in two or more of the independent path checks.
        # Read/verify each immutable fixture once per suite, retain only the
        # small metadata tuple (not the full node arrays).
        cls._checked_rules = {}

    def checked_rule(self, path):
        if path not in self._checked_rules:
            data, proven = prep.read_rule_proof_status(path)
            self._checked_rules[path] = (data["family"], data["domain"], proven)
        return self._checked_rules[path]

    def test_all_interval_rules_are_discovered_and_proofs_match(self):
        rules = ROOT / "rules"
        families = dict(family_directories(rules))
        paths = [p for p in rule_files(rules) if path_identity(p.relative_to(ROOT))[1] == "interval"]
        self.assertGreaterEqual(len(paths), 612)
        self.assertEqual(len(paths), len({p.name for p in paths}))
        # The original year-labelled families remain required, but the
        # literature catalogue can grow (for example the Fejér interpolation
        # families). Independently enumerate the canonical storage paths so
        # discovery cannot silently omit a newly registered interval family.
        canonical_paths = set((rules / "literature" / "1d" / "interval").glob("*/*/CA-*.json"))
        self.assertEqual(set(paths), canonical_paths)
        discovered = {path_identity(p.relative_to(ROOT))[0] for p in paths}
        self.assertTrue(set(INTERVAL_FOLDERS) <= discovered)
        self.assertTrue({"fejer_first_1933", "fejer_second_1933"} <= discovered)
        for family in ("fejer_first_1933", "fejer_second_1933"):
            folder = rules / "literature" / "1d" / "interval" / "interpolation" / family
            self.assertEqual(families[family], folder)
            self.assertEqual(domain_directory(rules, family, "interval"), folder)
        for family, slug in INTERVAL_FOLDERS.items():
            self.assertFalse((rules/family/"interval").exists())
            self.assertEqual(domain_directory(rules, family, "interval"),
                             rules/"literature"/"1d"/"interval"/"sym"/slug)
            self.assertTrue((families[family]/"family.json").is_file())
        for path in paths:
            with self.subTest(path=path.name):
                family, domain, proven = self.checked_rule(path)
                self.assertEqual(family, path_identity(path.relative_to(ROOT))[0])
                self.assertEqual(domain, "interval")
                self.assertTrue(proven, path)

    def test_symmetry_leaves_and_exact_copy_paths(self):
        from rule_paths import domain_directories, equivalent_rule_paths
        rules = ROOT / "rules"
        paths = {p for p in rule_files(rules) if "literature" in p.parts}
        self.assertEqual(paths, set((rules / "literature").glob("*d/*/*/*/CA-*.json")))
        leaves = domain_directories(rules, "womersley_2018")
        self.assertEqual({p.parent.name for _, p in leaves}, {"sym", "asym"})
        # Published nonsymmetric variants retain their logical source ID.
        path = "rules/literature/3d/tetra/asym/jaskowiec_sukumar_2020/CA-T3-01-1-PI-JN20.json"
        self.assertEqual(path_identity(path)[0], "jaskowiec_sukumar_2020_nonsym")
        # A multi-source polyhedral family retains unique IDs but is grouped by actual citation.
        path = "rules/literature/2d/sphere/sym/mclaren_1963/CA-S2-02-4-PI-PHS.json"
        self.assertEqual(path_identity(path)[0], "polyhedra_symmetric")
        self.assertIn(path, equivalent_rule_paths("rules/literature/2d/polyhedra_symmetric/sphere/CA-S2-02-4-PI-PHS.json"))
        for p in paths:
            family, domain, proven = self.checked_rule(p)
            self.assertEqual(path_identity(p.relative_to(ROOT))[:2], (family, domain))
            self.assertTrue(proven, p)

    def test_atlas_family_literature_resolution(self):
        from rule_paths import ATLAS_FOLDERS, literature_folders

        rules = ROOT / "rules"
        all_leaves = list(literature_folders(rules))
        for family in ATLAS_FOLDERS:
            with self.subTest(family=family):
                expected = [leaf for leaf in all_leaves if leaf[0] == family]
                self.assertEqual(list(literature_folders(rules, family)), expected)
                self.assertEqual(list(literature_folders(rules, family, "disk")), [])
        for family in ("equal_weights", "theoretical_weights"):
            leaves = list(literature_folders(rules, family, "interval"))
            self.assertEqual(leaves, [(family, "interval", rules / "literature" /
                                      "1d" / "interval" / "sym" / INTERVAL_FOLDERS[family])])

    def test_removed_even_degree_equal_weight_rules_have_proven_replacements(self):
        folder = domain_directory(ROOT / "rules", "equal_weights", "interval")
        candidates = [(path, json.loads(path.read_text())) for path in folder.glob("CA-*.json")]
        for degree, old_count in [(16, 27), (20, 39), (50, 204), (100, 784)]:
            with self.subTest(degree=degree):
                old = folder / f"CA-C1-{degree}-{old_count}-PI-EQW.json"
                self.assertFalse(old.exists())
                self.assertFalse(old.with_suffix(".proof").exists())
                self.assertTrue(any(rule["degree"] >= degree+1 and rule["points"] <= old_count
                                    and self.checked_rule(path)[2]
                                    for path, rule in candidates))

    def test_multidimensional_literature_layout_and_matching_proofs(self):
        from rule_paths import LITERATURE_HOMES, INTRINSIC_DIMENSION, domain_directories
        rules = ROOT / "rules"
        families = dict(family_directories(rules))
        for family in LITERATURE_HOMES:
            self.assertFalse((rules/family).exists())
            folder = families[family]
            self.assertIn(folder.relative_to(rules).parts[1], ("1d", "2d", "3d", "4d"))
            for domain, directory in domain_directories(rules, family):
                self.assertEqual(directory.relative_to(rules).parts[1], INTRINSIC_DIMENSION[domain])
                for path in directory.glob("CA-*.json"):
                    rel = path.relative_to(ROOT).as_posix()
                    self.assertEqual(path_identity(rel)[:2], (family, domain))
                    actual_family, actual_domain, proven = self.checked_rule(path)
                    self.assertEqual((actual_family, actual_domain), (family, domain))
                    self.assertTrue(proven, rel)
        self.assertEqual(domain_directory(rules, "womersley_2018", "sphere").relative_to(rules).parts[1], "2d")
        self.assertEqual(family_directory(rules, "diallo_worku_2026").relative_to(rules).parts[1], "2d")
        self.assertEqual(domain_directory(rules, "diallo_worku_2026", "prism").relative_to(rules).parts[1], "3d")
        self.assertEqual(relocated_rule_path("rules/diallo_worku_2026/prism/CA-W3-05-16-PI-DW.json"),
                         "rules/literature/3d/prism/sym/diallo_worku_2026/CA-W3-05-16-PI-DW.json")
        with self.assertRaises(ValueError):
            path_identity("rules/literature/3d/womersley_2018/sphere/CA-S2-03-6-PI-WO.json")

    def test_relocated_literature_and_split_interval_ignore_old_folders(self):
        import tempfile
        from rule_paths import domain_rule_files
        with tempfile.TemporaryDirectory() as tmp:
            rules = Path(tmp)/"rules"
            own = rules/"atlas/asym/equal_weights"
            interval = rules/"literature/1d/equal_weights_1874/interval"
            home = rules/"literature/2d/diallo_worku_2026"
            solid = rules/"literature/3d/diallo_worku_2026/prism"
            old_own = rules/"equal_weights/interval"
            old_lit = rules/"diallo_worku_2026/prism"
            for folder in (own, interval, home, solid, old_own, old_lit):
                folder.mkdir(parents=True, exist_ok=True)
            for folder in (own, home, old_own.parent, old_lit.parent):
                (folder/"family.json").write_text("{}")
            eq = "CA-C1-03-2-PI-EQW.json"
            dw = "CA-W3-05-16-PI-DW.json"
            for folder, name in ((interval,eq),(old_own,eq),(solid,dw),(old_lit,dw)):
                (folder/name).write_text("{}")
            self.assertEqual(dict(family_directories(rules)), {
                "equal_weights": own, "diallo_worku_2026": home})
            self.assertEqual(family_directory(rules, "diallo_worku_2026"), home)
            self.assertEqual(domain_directory(rules, "diallo_worku_2026", "prism"), solid)
            self.assertEqual(domain_directory(rules, "equal_weights", "interval"), interval)
            self.assertEqual(domain_rule_files(rules, "interval"), [interval/eq])
            self.assertEqual(domain_rule_files(rules, "prism"), [solid/dw])
            self.assertTrue((old_own/eq).is_file())
            self.assertTrue((old_lit/dw).is_file())

    def test_mixed_family_and_links(self):
        rules = ROOT/"rules"
        self.assertEqual(family_directory(rules, "gauss_legendre"), rules/"literature"/"1d"/"interval"/"sym"/"gauss_legendre_1814")
        self.assertEqual(domain_directory(rules, "gauss_legendre", "triangle"),
                         rules/"literature"/"2d"/"triangle"/"sym"/"gauss_legendre_1814")
        old = "rules/gauss_kronrod/interval/CA-C1-05-3-PI-GK.json"
        new = "rules/literature/1d/interval/sym/gauss_kronrod_1964/CA-C1-05-3-PI-GK.json"
        self.assertEqual(relocated_rule_path(old), new)
        self.assertEqual(path_identity(old), path_identity(new))
        self.assertEqual(prep.canonical_rule_path(new), new)
        rule = {"family": "gauss_kronrod", "domain": "interval", "id": "CA-C1-05-3-PI-GK"}
        self.assertTrue(atlas.rule_url(rule).endswith("/"+new))
        self.assertEqual(prep.family_role(ROOT/new), "literature")
        with self.assertRaises(ValueError):
            prep.canonical_rule_path("rules/literature/1d/no_such_family/interval/CA-A.json")
