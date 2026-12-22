"""Cross-check square pyramid geometry, integration and certification."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import atlas_symmetry
import build_atlas
import pyramid
import verify_rigorous


class PyramidTests(unittest.TestCase):
    def test_domain(self):
        for p in [(1, -1, 0), (0, 0, 1), (-.5, .25, .5)]:
            self.assertEqual(pyramid.margin(*p), 0)
        for p in [(0, 0, -.01), (0, -.6, .5), (0, 0, 1.01)]:
            self.assertLess(build_atlas.margin("pyramid", np.array([p])), 0)
        maps = atlas_symmetry.domain_maps("pyramid")
        self.assertEqual(len(maps), 8)
        self.assertEqual(atlas_symmetry.schoenflies("pyramid", maps), "C4v")
        for g in maps:
            np.testing.assert_array_equal(g[:, 2], [0, 0, 1])

    def test_product(self):
        x, w = build_atlas.gauss_jacobi(3, 0)
        t, v = build_atlas.gauss_jacobi(3, 2)
        rule = []
        for i, j, k in product(range(3), repeat=3):
            z = (1 + t[k])/2
            rule.append([(1-z)*x[i], (1-z)*x[j], z, w[i]*w[j]*v[k]/8])
        X, W = np.array(rule)[:, :3], np.array(rule)[:, 3]
        self.assertLess(build_atlas.moment_residual("pyramid", 5, X, W), 1e-14)
        check = verify_rigorous.stored_check("pyramid", 5,
                                             [list(map(Fraction, p)) for p in X], list(map(Fraction, W)))
        self.assertTrue(check["res_ok"])
        self.assertEqual(check["quality_exact"], "PI")
        self.assertEqual(pyramid.moment(2, 0, 0), Fraction(4, 15))

    def test_rule_id_and_quality(self):
        rule = dict(id="CA-P3-01-1-PI-MPC", family="minimal_pointcount_for_degree_n_PI",
                    domain="pyramid", degree=1, dimension=3, points=1, symmetry="full",
                    quality="PI", nodes=[[0, 0, .25]], weights=[4/3], _path=__file__)
        errors = build_atlas._check_rule_data(rule["family"], "MPC", "PI", "pyramid", rule,
                                              rule["id"] + ".json", require_proof=False)
        self.assertEqual(errors, [])

    def test_centroid_proof(self):
        X = np.array([[0., 0., .25]])
        proof = verify_rigorous.prove("pyramid", 1, X, np.array([4/3]), X, 0)
        self.assertTrue(proof["proved"])
        self.assertEqual(proof["quality_proved"], "PI")
        self.assertEqual(proof["mode"], "sym8")
