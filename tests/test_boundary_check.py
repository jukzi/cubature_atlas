import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import boundary_check as bc


def load(path):
    d = json.load(open(os.path.join(ROOT, "rules", path)))
    A = np.array(d["nodes"])
    return d, A[:, :-1], A[:, -1]


class BoundaryCheckTest(unittest.TestCase):
    def test_family_rules_pass(self):
        for path, rec in (("boundary_collocated/square/CA-C2-11-48-PI-SBP.json", None),
                          ("boundary_collocated/triangle/CA-T2-16-75-PI-SBP.json", None),
                          ("boundary_collocated/cube/CA-C3-07-106-PI-SBP.json", True),
                          ("boundary_collocated/tetra/CA-T3-05-48-PI-SBP.json", True),
                          ("boundary_collocated_recursive/tetra/CA-T3-02-7-PI-SBR.json", False)):
            d, X, W = load(path)
            self.assertTrue(bc.is_boundary_collocated(d["domain"], X, W, d["degree"], d["symmetry"]), path)
            self.assertEqual(bc.is_recursive(d["domain"], X, W, d["degree"], d["symmetry"]), rec, path)

    def test_interior_rule_fails(self):
        import glob
        path = sorted(glob.glob(os.path.join(ROOT, "rules", "fully_symmetric", "square", "*.json")))[3]
        d = json.load(open(path))
        A = np.array(d["nodes"])
        self.assertFalse(bc.is_boundary_collocated("square", A[:, :-1], A[:, -1], d["degree"], d["symmetry"]))

    def test_lower_facet_degree_fails(self):
        d, X, W = load("boundary_collocated/square/CA-C2-11-48-PI-SBP.json")
        self.assertFalse(bc.is_boundary_collocated("square", X, W, 13, "full"))   # LGL edge nodes carry degree 11 only


if __name__ == "__main__":
    unittest.main()
