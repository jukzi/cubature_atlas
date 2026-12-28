"""Regression for numerical group averaging of invariant polynomial blocks."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import minimize_l2 as l2


class InvariantRankTests(unittest.TestCase):
    def ranks(self, domain, n, X, W):
        group = l2.rule_group(domain, X, W)
        basis = l2.C.Basis(domain, n, check_ortho=False)
        reduced = l2.Reduced(domain, basis, X, W, group)
        return len(group), [Q.shape[0] for _, Q in reduced.blocks]

    def test_cube_degree_23_odd_blocks_have_zero_rank(self):
        # The 48 signed permutations give a full cubic symmetry orbit.
        X = np.array([np.array(p) * np.array(s)
                      for p in itertools.permutations((.2, .4, .7))
                      for s in itertools.product((-1, 1), repeat=3)])
        group, ranks = self.ranks("cube", 23, X, np.full(len(X), 8 / len(X)))
        self.assertEqual(group, 48)
        expected = [sum(a + b + c == k // 2 for a in range(k // 2 + 1)
                        for b in range(a + 1) for c in range(b + 1))
                    if k % 2 == 0 else 0 for k in range(24)]
        self.assertEqual(ranks, expected)

    def test_tetrahedral_odd_invariants_are_retained(self):
        # Full S4 symmetry is not central inversion. Its degree-three
        # invariant must not disappear as a side effect of the noise floor.
        X = np.array([p[1:] for p in itertools.permutations((.1, .2, .3, .4))])
        group, ranks = self.ranks("tetra", 9, X, np.full(len(X), 1 / (6 * len(X))))
        self.assertEqual(group, 24)
        expected = [sum(2 * a + 3 * b + 4 * c == k
                        for a in range(k // 2 + 1)
                        for b in range(k // 3 + 1)
                        for c in range(k // 4 + 1)) for k in range(10)]
        self.assertEqual(ranks, expected)


if __name__ == "__main__":
    unittest.main()
