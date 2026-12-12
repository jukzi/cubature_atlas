"""Regression tests for the tetrahedral Jacobi enclosures."""

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import verify_rigorous as vr


class TetraEnclosures(unittest.TestCase):
    def setUp(self):
        vr._tab_cache.clear()
        self.addCleanup(vr._tab_cache.clear)
        self.x = np.array([[0., 0., 1.], [.25, .25, .25], [.1, .2, .4]])
        self.idx = [(5, 0, 3), (0, 0, 0), (1, 4, 2), (1, 0, 7), (0, 3, 0)]

    def test_selected_exact_quotients(self):
        args = (3, vr.Fraction(-1, 8), vr.Fraction(3, 4), 12)
        full = vr.homog_jacobi_int(*args)
        degrees = [0, 3, 7, 12]
        for order, count in enumerate((1, 3, 6)):
            sparse = vr.homog_jacobi_int(*args, order=order, degrees=degrees)
            for j in range(count):
                self.assertEqual(sparse[j], [x if k in degrees else None for k, x in enumerate(full[j])])
            self.assertEqual(sparse[count:], [None] * (6 - count))

    def test_sparse_point_orders(self):
        # The same centre is requested with and without gradients.
        par = SimpleNamespace(dom="tetra", idx=self.idx)
        zero = np.zeros_like(self.x)
        val, grad = vr.pkd_enclosure(par, 8, self.x, zero, False)
        self.assertEqual(grad, [])
        other, grad = vr.pkd_enclosure(par, 8, self.x, zero, True)
        np.testing.assert_array_equal(val, other)
        self.assertEqual(len(grad), 3)
        maps = vr.pkd_index_maps("tetra", self.idx)
        full = vr.pkd_factor_tables("tetra", 8, self.idx, maps, self.x)
        for order in (0, 1):
            partial = vr.pkd_factor_tables("tetra", 8, self.idx, maps, self.x, order=order)
            for key, endpoints in partial.items():
                np.testing.assert_array_equal(endpoints, full[key])

    def test_sparse_box_matches_dense(self):
        rad = np.full_like(self.x, 1e-13)
        dense = vr.full_indices(3, 8)
        rows = [dense.index(a) for a in self.idx]

        def evaluate(idx):
            par = SimpleNamespace(dom="tetra", idx=idx)
            val, grad = vr.pkd_enclosure(par, 8, self.x, rad, True)
            return np.array([val] + grad)

        np.testing.assert_array_equal(evaluate(self.idx), evaluate(dense)[:, :, rows])

    def test_batched_derivatives_match_scalar(self):
        a = (self.x[:, 0] - 1e-12, self.x[:, 0] + 1e-12)
        unit = (np.ones(3), np.ones(3))
        for alphas in ([2], [2, 4, 18]):
            batch = vr.homog_jacobi_box(np.array(alphas, dtype=float)[:, None], a, unit, 8, False)
            for row, alpha in enumerate(alphas):
                scalar = vr.homog_jacobi_box(alpha, a, unit, 8)
                for order, values in batch.items():
                    np.testing.assert_array_equal(np.array(values)[:, :, row], scalar[order])


class SimplexIntegrals(unittest.TestCase):
    def test_exact_contraction_matches_monomials(self):
        import math
        from itertools import product
        from fractions import Fraction

        for domain, dim in (("tetra", 3), ("triangle", 2)):
            idx = vr.full_indices(dim, 7)
            expected = []
            for a in idx:
                coeffs = [vr.shifted_legendre_coeffs(k) for k in a]
                total = Fraction()
                for js in product(*(range(k + 1) for k in a)):
                    num = math.prod(c[j] * math.factorial(j) for c, j in zip(coeffs, js))
                    total += Fraction(num, math.factorial(sum(js) + dim))
                expected.append(total)
            self.assertEqual(vr._exact_integrals(domain, idx), expected)
