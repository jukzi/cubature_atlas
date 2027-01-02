"""Regression tests for the sequential boundary-flag fast paths."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import boundary_check as bc
import build_atlas as atlas


class BoundaryDerivedTest(unittest.TestCase):
    def test_domain_and_symmetry_prechecks_do_not_hydrate(self):
        for dom in bc.NO_BOUNDARY:
            rule = atlas.LazyRule(domain=dom, symmetry="full", degree=3, _path="nonexistent.json")
            self.assertEqual(atlas.rule_boundary_flags(rule), (None, None))
            self.assertNotIn("nodes", rule)
            self.assertNotIn("weights", rule)
        for dom, symmetry, expected in (("disk", "c4", (False, None)),
                                        ("disk", "d3", (False, None)),
                                        ("triangle", "none", (False, None)),
                                        ("tetra", "none", (False, False))):
            rule = atlas.LazyRule(domain=dom, symmetry=symmetry, degree=3, _path="nonexistent.json")
            self.assertEqual(atlas.rule_boundary_flags(rule), expected)
            self.assertNotIn("nodes", rule)
        self.assertIsNone(bc.flags_without_nodes("disk", "d2"))
        self.assertIsNone(bc.flags_without_nodes("cube", "full"))
        self.assertIsNone(bc.flags_without_nodes("cone", "none"))
        self.assertIsNone(bc.flags_without_nodes("cylinder", "none"))

    def test_reuse_only_identical_ordered_facets(self):
        P = np.array([[0., 1.], [1., 0.]])
        near = P.copy()
        near[0, 0] = np.nextafter(0., 1.)
        faces = [P, P.copy(), P[::-1], near, P.astype(np.float32)]
        self.assertEqual(len(list(bc._distinct_facets(faces))), 4)
        with patch.object(bc, "facets", return_value=([P, P.copy()], "box", 2)), \
             patch.object(bc, "has_positive_rule", return_value=True) as check:
            self.assertTrue(bc.facets_have_rules("cube", np.zeros((1, 3)), 1))
            self.assertEqual(check.call_count, 1)
        with patch.object(bc, "facets", return_value=([P, near], "box", 2)), \
             patch.object(bc, "has_positive_rule", side_effect=[True, False]) as check:
            self.assertFalse(bc.facets_have_rules("cube", np.zeros((1, 3)), 1))
            self.assertEqual(check.call_count, 2)

    def test_shared_upper_facet_check(self):
        # Degree-three Lobatto tensor grid, with all recursive traces.
        for dom, dim in (("cube", 3), ("tesseract", 4)):
            grid = np.indices((3,) * dim).reshape(dim, -1).T
            X = grid.astype(float)-1
            W = np.prod(np.array([1., 4., 1.])[grid] / 3, axis=1)
            with patch.object(bc, "facets_have_rules", wraps=bc.facets_have_rules) as check:
                self.assertEqual(atlas.boundary_flags(dom, X, W, 3, "full"), (True, True))
                self.assertEqual(sum(call.args[0] == dom for call in check.call_args_list), 1)
            self.assertEqual(bc.is_recursive(dom, X, W, 3, "full"), True)
        X = np.vstack([np.eye(3), -np.eye(3)])
        self.assertEqual(atlas.boundary_flags("cube", X, np.ones(6), 1, "full"), (True, False))
        self.assertEqual(atlas.boundary_flags("cube", X, -np.ones(6), 1, "full"), (False, False))

    def test_cold_cache_deduplication_and_warm_lazy_reuse(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"ATLAS_CACHE_DIR": td}):
            path = Path(td)/"cube.json"
            X = np.indices((2,)*3).reshape(3, -1).T*2.-1
            path.write_text(json.dumps({"dimension": 3, "nodes": [list(x)+[1.] for x in X]}))
            common = dict(domain="cube", symmetry="full", degree=1, _path=str(path), _sha="cube")
            rule = atlas.LazyRule(common)
            duplicate = atlas.LazyRule(common, _path="nonexistent", _bc=False, _rec=False)
            no_boundary = atlas.LazyRule(domain="line_gauss", symmetry="full", degree=3,
                                         _path="nonexistent", _sha="x")
            non_symmetric = atlas.LazyRule(domain="tetra", symmetry="none", degree=3,
                                          _path="nonexistent", _sha="y")
            fams = [{"rules": [rule, no_boundary, duplicate, non_symmetric]}]
            with patch.object(atlas, "_boundary_flags_job", wraps=atlas._boundary_flags_job) as check:
                atlas.precompute_derived(fams, jobs=1)
                self.assertEqual(check.call_count, 1)
            for rec in (rule, duplicate):
                self.assertEqual((rec["_bc"], rec["_rec"]), (True, True))
            self.assertEqual((no_boundary["_bc"], no_boundary["_rec"]), (None, None))
            self.assertEqual((non_symmetric["_bc"], non_symmetric["_rec"]), (False, False))
            for rec in (duplicate, no_boundary, non_symmetric):
                self.assertNotIn("nodes", rec)
            cache = json.loads(Path(atlas.derived_cache_path()).read_text())
            self.assertEqual(len(cache), 3)
            warm = atlas.LazyRule(common, _path="nonexistent")
            with patch.object(atlas, "_boundary_flags_job", side_effect=AssertionError("warm cache missed")):
                atlas.precompute_derived([{"rules": [warm]}], jobs=1)
            self.assertEqual((warm["_bc"], warm["_rec"]), (True, True))
            self.assertNotIn("nodes", warm)


if __name__ == "__main__":
    unittest.main()
