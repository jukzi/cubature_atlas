import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import boundary_check as bc
from rule_paths import relocated_rule_path


def load(path):
    with open(os.path.join(ROOT, relocated_rule_path("rules/"+path)), encoding="utf8") as fh:
        d = json.load(fh)
    A = np.array(d["nodes"])
    return d, A[:, :-1], A[:, -1]


class BoundaryCheckTest(unittest.TestCase):
    def test_family_rules_pass(self):
        for path, rec in (("boundary_collocated/square/CA-C2-11-48-PI-SBP.json", None),
                          ("boundary_collocated/triangle/CA-T2-16-75-PI-SBP.json", None),
                          ("boundary_collocated/cube/CA-C3-07-106-PI-SBP.json", True),
                          ("boundary_collocated/tetra/CA-T3-05-48-PI-SBP.json", True),
                          ("boundary_collocated_recursive/tetra/CA-T3-02-8-PI-SBR.json", True)):
            d, X, W = load(path)
            self.assertTrue(bc.is_boundary_collocated(d["domain"], X, W, d["degree"], d["symmetry"]), path)
            self.assertEqual(bc.is_recursive(d["domain"], X, W, d["degree"], d["symmetry"]), rec, path)

    def test_rule_without_corners_is_not_recursive(self):
        V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        M = np.array([(V[i] + V[j]) / 2 for i in range(4) for j in range(i + 1, 4)])   # the six edge midpoints
        W = np.full(6, 1 / 36)
        self.assertTrue(bc.is_boundary_collocated("tetra", M, W, 1, "full"))
        self.assertFalse(bc.is_recursive("tetra", M, W, 1, "full"))

    def test_tesseract_traces(self):
        facets = np.vstack([np.eye(4), -np.eye(4)])
        self.assertTrue(bc.is_boundary_collocated("tesseract", facets, np.full(8, 2.), 1, "full"))
        self.assertFalse(bc.is_recursive("tesseract", facets, np.full(8, 2.), 1, "full"))
        grid = np.indices((3,)*4).reshape(4, -1).T
        points = grid.astype(float) - 1
        weights = np.prod(np.array([1., 4., 1.])[grid] / 3, axis=1)
        self.assertTrue(bc.is_recursive("tesseract", points, weights, 3, "full"))
        self.assertFalse(bc.is_recursive("tesseract", points, weights, 5, "full"))

    def test_pentatope_traces(self):
        # Vertices and tetrahedron centres integrate quadratics on every facet,
        # but their triangular traces have only vertices.
        vertices = np.eye(5)
        points = np.vstack([vertices, (1-vertices)/4])[:, :4]
        weights = np.repeat([1/1080, 1/135], 5)
        self.assertTrue(bc.is_boundary_collocated("pentatope", points, weights, 2, "full"))
        self.assertFalse(bc.is_recursive("pentatope", points, weights, 2, "full"))
        self.assertFalse(bc.is_boundary_collocated("pentatope", points, weights, 3, "full"))
        self.assertEqual(bc.facet_degree("pentatope", 3), 4)

    def test_interior_rule_fails(self):
        import glob
        path = sorted(glob.glob(os.path.join(ROOT, "rules", "atlas/sym/PI", "square", "*.json")))[3]
        with open(path, encoding="utf8") as fh:
            d = json.load(fh)
        A = np.array(d["nodes"])
        self.assertFalse(bc.is_boundary_collocated("square", A[:, :-1], A[:, -1], d["degree"], d["symmetry"]))

    def test_lower_facet_degree_fails(self):
        d, X, W = load("boundary_collocated/square/CA-C2-11-48-PI-SBP.json")
        self.assertFalse(bc.is_boundary_collocated("square", X, W, 13, "full"))   # LGL edge nodes carry degree 11 only

    def test_simplex_facet_degree_is_2p(self):
        self.assertEqual([bc.facet_degree("tetra", n) for n in (1, 2, 3, 4)], [2, 2, 4, 4])
        self.assertEqual(bc.facet_degree("cube", 3), 3)
        V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
        # the four vertices are exact for degree 1, but their faces carry no positive degree-2 rule
        self.assertFalse(bc.is_boundary_collocated("tetra", V, np.full(4, 1 / 24), 1, "full"))

    def test_prism_faces(self):
        # the edge midpoints of both triangles: exact to degree 2 on the triangles, degree 1 on the squares
        mid = np.array([(x, y, z) for x, y in ((0.5, 0.0), (0.5, 0.5), (0.0, 0.5)) for z in (-1.0, 1.0)])
        self.assertTrue(bc.is_boundary_collocated("prism", mid, np.ones(6), 1, "full"))
        self.assertFalse(bc.is_boundary_collocated("prism", mid, np.ones(6), 3, "full"))
        self.assertFalse(bc.is_boundary_collocated("prism", mid[:4], np.ones(4), 1, "full"))

    def test_ball_and_shell_boundary_spheres(self):
        octahedron = np.vstack([np.eye(3), -np.eye(3)])
        self.assertTrue(bc.is_boundary_collocated("ball", octahedron, np.ones(6), 3, "full"))
        self.assertFalse(bc.is_boundary_collocated("ball", octahedron, np.ones(6), 4, "full"))
        both = np.vstack([octahedron, 0.5 * octahedron])
        self.assertTrue(bc.is_boundary_collocated("shell", both, np.ones(12), 3, "full"))
        self.assertFalse(bc.is_boundary_collocated("shell", octahedron, np.ones(6), 3, "full"))   # inner sphere empty

    def test_disk_boundary_circle(self):
        ring = np.array([(1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)], float)
        self.assertTrue(bc.is_boundary_collocated("disk", ring, np.ones(5), 3, "d4"))
        self.assertFalse(bc.is_boundary_collocated("disk", ring, np.ones(5), 4, "d4"))   # four circle nodes: degree 3 only
        self.assertFalse(bc.is_boundary_collocated("disk", ring, np.ones(5), 3, "c4"))


if __name__ == "__main__":
    unittest.main()
