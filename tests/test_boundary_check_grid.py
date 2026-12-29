"""The product-grid shortcut of boundary_check.has_positive_rule agrees with the general NNLS computation."""
import glob
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import boundary_check as B


def lobatto_grid(m):
    x = np.sort(np.concatenate([[-1.0, 1.0], np.polynomial.legendre.Legendre.basis(m - 1).deriv().roots()]))
    return np.array([(a, b) for a in x for b in x])


class GridShortcutTests(unittest.TestCase):
    def test_axes_detected_only_for_full_grids(self):
        P = lobatto_grid(5)
        self.assertEqual([len(a) for a in B._grid_axes(P)], [5, 5])
        self.assertIsNone(B._grid_axes(P[1:]))                 # one point missing
        self.assertIsNone(B._grid_axes(np.vstack([P, [[0.123, 0.456]]])))   # extra point

    def test_real_and_genuinely_complex_coordinates(self):
        # Polynomial root routines may use a complex dtype even for an
        # exactly real Lobatto grid. Only zero imaginary parts are admissible.
        real = lobatto_grid(5).real
        as_complex = real.astype(complex)
        self.assertEqual([len(a) for a in B._grid_axes(as_complex)], [5, 5])
        for fast in (True, False):
            self.assertTrue(B.has_positive_rule(as_complex, "box", 2, 7, fast=fast))
        nonreal = as_complex.copy()
        nonreal[0, 0] += 1e-16j
        self.assertIsNone(B._grid_axes(nonreal))
        for fast in (True, False):
            self.assertFalse(B.has_positive_rule(nonreal, "box", 2, 7, fast=fast))
        # The nonnegative solver has a real moment system; it must not
        # silently discard imaginary components either.
        self.assertTrue(np.array_equal(B.nnls(np.eye(2, dtype=complex), np.ones(2)), np.ones(2)))
        with self.assertRaises(ValueError):
            B.nnls(np.eye(2, dtype=complex) * (1 + 1j), np.ones(2))

    def test_same_answer_as_general_computation(self):
        P = lobatto_grid(6)                                    # exact to degree 2*6-3 = 9 per axis
        for d in (3, 7, 9, 10, 12):
            self.assertEqual(B.has_positive_rule(P, "box", 2, d), B.has_positive_rule(P, "box", 2, d, fast=False), d)
        self.assertTrue(B.has_positive_rule(P, "box", 2, 9))

    def test_failing_grid_falls_back(self):
        x = np.array([-1.0, -0.2, 0.9, 1.0])                   # no positive rule of degree 5 on these four points
        P = np.array([(a, b) for a in x for b in x])
        self.assertEqual(B.has_positive_rule(P, "box", 2, 5), B.has_positive_rule(P, "box", 2, 5, fast=False))
        self.assertFalse(B.has_positive_rule(P, "box", 2, 9))

    def test_stored_cube_rules(self):
        for f in sorted(glob.glob(os.path.join(ROOT, "rules", "atlas/sym/boundary_collocated", "cube", "CA-C3-0[3-9]-*.json")))[:4]:
            with open(f, encoding="utf8") as fh:
                r = json.load(fh)
            a = np.array(r["nodes"])
            fs, kind, k = B.facets("cube", a[:, :3])
            for P in fs:
                self.assertEqual(B.has_positive_rule(P, kind, k, r["degree"]),
                                 B.has_positive_rule(P, kind, k, r["degree"], fast=False), f)


if __name__ == "__main__":
    unittest.main()
