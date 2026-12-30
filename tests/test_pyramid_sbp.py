"""Finite-volume pyramid faces and boundary-collocated search."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "code")]
import boundary_check as bc
import build_atlas as atlas
import family_search
import pyramid_sbp


class PyramidBoundary(unittest.TestCase):
    def test_pyramid_edges_and_faces(self):
        X = np.vstack([pyramid_sbp.orbit(1,0,0), pyramid_sbp.orbit(1,1,.5)])
        W = np.full(8,1/6)
        self.assertTrue(bc.is_boundary_collocated("pyramid",X,W,1,"full"))
        self.assertFalse(bc.is_boundary_collocated("pyramid",X,W,3,"full"))
        self.assertFalse(bc.is_boundary_collocated("pyramid",X[:4],W[:4],1,"full"))
        self.assertFalse(bc.is_boundary_collocated("pyramid",X[4:],W[4:],1,"full"))
        self.assertIsNone(bc.is_boundary_collocated("torus",X,W,1,"full"))

    def test_volume_and_trace_moments(self):
        for degree in (1,2,3):
            with self.subTest(degree=degree):
                X,W = pyramid_sbp.search(degree,seed=42,seconds=4,tries=1)
                self.assertLess(atlas.moment_residual("pyramid",degree,X,W),atlas.RES_TOL)
                self.assertGreater(min(W),0)
                self.assertGreaterEqual(atlas.margin("pyramid",X),-atlas.INSIDE_TOL)
                self.assertEqual(atlas.rule_symmetry_key(dict(domain="pyramid",nodes=X,weights=W)),"full")
                self.assertTrue(bc.is_boundary_collocated("pyramid",X,W,degree,"full"))

    def test_search_scope(self):
        self.assertIn("pyramid",family_search.DOMAINS["boundary_collocated"])
        self.assertNotIn("pyramid",family_search.DOMAINS["boundary_collocated_recursive"])
        self.assertNotIn("torus",family_search.DOMAINS["boundary_collocated"])


if __name__=="__main__":
    unittest.main()
