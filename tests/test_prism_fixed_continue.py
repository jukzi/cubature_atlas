"""Prism fixed-weight degree elevation uses independent complete D3h strata."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import prism_fixed_continue as search


class PrismFixedContinueTest(unittest.TestCase):
    def test_added_orbit_strata(self):
        rng = np.random.default_rng(42)
        rows = np.array([search.add_orbit(rng, k) for k in range(5)])
        # centroid pair, median plane/pair, general plane/pair
        assert [search.size(row[None, :]) for row in rows] == [2, 3, 6, 6, 12]
        assert [search.ndof(row[None, :]) for row in rows] == [1, 1, 2, 2, 3]
        assert search.size(rows) == 29
        assert search.ndof(rows) == 9
        X, _ = search.expand(rows)
        assert np.all(X[:, :2] > 0) and np.all(X[:, :2].sum(axis=1) < 1)
        assert np.all(np.abs(X[:, 2]) < 1)
        assert len(set(map(tuple, X))) == 29
