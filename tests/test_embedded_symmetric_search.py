import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from embedded_symmetric_search import find_companion, group_maps, orbit_indices, lower_degree_witness
from symmetric_embedding import is_symmetric_embedded
import embedding


class SymmetricFixedNodeSearch(unittest.TestCase):
    def test_lower_degree_witness_matches_strict_raw_gate(self):
        with patch("embedded_symmetric_search.es.atlas.moment_residual", return_value=7.334e-12):
            self.assertFalse(lower_degree_witness("cone", 11, [], []))
            self.assertFalse(lower_degree_witness("triangle", 17, [], []))
            self.assertTrue(lower_degree_witness("triangle", 18, [], []))
        with patch("embedded_symmetric_search.es.atlas.moment_residual", return_value=2e-11):
            self.assertTrue(lower_degree_witness("cone", 11, [], []))

    def test_gauss_product_orbits_and_companion(self):
        x, w = np.polynomial.legendre.leggauss(3)
        nodes = [list(p) for p in itertools.product(x, x)]
        weights = [float(a*b) for a,b in itertools.product(w,w)]
        rule = dict(domain="square", dimension=2, degree=5, points=9,
                    quality="PI", nodes=nodes, weights=weights)
        groups = list(group_maps(rule))
        orbits = orbit_indices(rule, groups[0])
        self.assertEqual(sorted(len(o) for o in orbits), [1, 4, 4])
        companion = find_companion(rule, 5, seed=42, trials=4)
        self.assertIsNotNone(companion)
        self.assertLess(companion["points"], rule["points"])
        paired = dict(rule, embedding=companion)
        self.assertEqual(embedding.validate(paired), [])
        self.assertTrue(is_symmetric_embedded(paired))


if __name__ == "__main__":
    unittest.main()
