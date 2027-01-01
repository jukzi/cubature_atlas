"""Independent contracts for the new symmetric Atlas families."""
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_atlas as atlas
import family_checks
import search_plan
from prepare_pr_rules import should_minimize
from rule_io import write_rule
from rule_paths import family_directory, path_identity


class SymmetricFamiliesTest(unittest.TestCase):
    def test_paths_and_metadata(self):
        expected = {"symmetric_equal_weights": ("equal_weights", "SEQW"),
                    "symmetric_theoretical_weights": ("theoretical_weights", "STW"),
                    "symmetric_embedded": ("embedded", "SEMB"),
                    "symmetric_interpolation": ("interpolation", "SINTP"),
                    **{f"symmetric_pointcount_for_degree_n_{q}": (q, "SMPCPO" if q == "PO" else "SMPC") for q in ("NI", "NO", "PO")}}
        for fid, (name, tag) in expected.items():
            with self.subTest(fid=fid):
                path = family_directory(ROOT / "rules", fid)
                self.assertEqual(path, ROOT / "rules/atlas/sym" / name)
                meta = json.loads((path / "family.json").read_text())
                self.assertEqual((meta["id"], meta["tag"]), (fid, tag))
                self.assertTrue(atlas.valid_family_filter(meta["filter"]))
                file = f"rules/atlas/sym/{name}/square/CA-C2-01-1-{meta['quality']}-{tag}.json"
                self.assertEqual(path_identity(file)[0], fid)

    def check_rule(self, family, nodes, weights, symmetry="full"):
        folder = family_directory(ROOT / "rules", family)
        meta = json.loads((folder / "family.json").read_text())
        rid = f"CA-C2-01-{len(nodes)}-PI-{meta['tag']}"
        rule = dict(id=rid, domain="square", family=family, degree=1, quality="PI",
                    dimension=2, points=len(nodes), status="proposed", origin="found",
                    symmetry=symmetry, nodes=nodes, weights=weights)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / (rid + ".json")
            write_rule(path, rule)
            family_checks.check_file(folder, path, runpy.run_path(str(folder/"check.py"))["check"])

    def test_fixed_weights_and_symmetry_are_independent(self):
        for fid in ("symmetric_equal_weights", "symmetric_theoretical_weights"):
            self.check_rule(fid, [[0, 0]], [4])
            with self.assertRaisesRegex(ValueError, "symmetry"):
                self.check_rule(fid, [[-.5, 0],[.5, 0]], [2, 2])
            self.assertFalse(should_minimize("own", "square", "PI", fid))
        # Symmetric, exact degree-one rule with unequal theoretical densities.
        with self.assertRaisesRegex(ValueError, "theoretical weights"):
            self.check_rule("symmetric_theoretical_weights", [[0,0],[.5,0],[-.5,0],[0,.5],[0,-.5]], [.8]*5)

    def test_interpolation_structural_exclusions(self):
        for dom in search_plan.CENTRAL:
            self.assertFalse(search_plan.meaningful("symmetric_interpolation", dom, 3))
        for dom in ("triangle", "tetra", "pentatope", "pyramid", "prism", "cone"):
            self.assertTrue(search_plan.meaningful("symmetric_interpolation", dom, 2))
        self.assertFalse(search_plan.meaningful("symmetric_interpolation", "prism", 1))
        self.assertFalse(search_plan.meaningful("symmetric_interpolation", "pyramid", 1))
        self.assertTrue(search_plan.meaningful("symmetric_interpolation", "cone", 1))
        self.assertFalse(search_plan.meaningful("symmetric_embedded", "disk", 6))

    def test_independent_planner_coverage(self):
        from collections import defaultdict
        R = search_plan.Record
        cat = defaultdict(list, {("symmetric_equal_weights", "disk"): [R("symmetric_equal_weights", "disk", 7, 16, Path("dummy"), False)],
                                 ("equal_weights", "disk"): [R("equal_weights", "disk", 7, 14, Path("dummy2"), False)]})
        cover = search_plan.category_coverage(cat, {}, 10, {"equal_weights", "symmetric_equal_weights"})
        self.assertEqual(cover["equal_weights", "disk"][7], 14)
        self.assertEqual(cover["symmetric_equal_weights", "disk"][7], 16)

    def test_embedded_cleanup_uses_pair_cost_and_exact_degree(self):
        from cleanup_rules import superseder
        family = "symmetric_embedded"
        base = dict(id="base", family=family, domain="square", degree=7, n=20, w2=1., pair_cost=(25, 10))
        higher = dict(base, id="higher", degree=9, n=19, pair_cost=(20, 9))
        worse = dict(base, id="worse", n=19, pair_cost=(30, 11))
        better = dict(base, id="better", n=22, pair_cost=(24, 10))
        index = {(family, "square"): [base, higher, worse, better]}
        self.assertEqual(superseder(base, {"base", "higher", "worse", "better"}, index)[0]["id"], "better")


if __name__ == "__main__":
    unittest.main()
