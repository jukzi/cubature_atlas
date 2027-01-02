"""Regression tests for the tetrahedral Jacobi enclosures."""

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import verify_rigorous as vr


class OutwardRounding(unittest.TestCase):
    def assert_matches_nextafter(self, a):
        original = a.tobytes()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for fn, direction in ((vr.up, np.inf), (vr.dn, -np.inf)):
                expected = np.nextafter(a, direction)
                actual = fn(a)
                self.assertEqual(expected.dtype, actual.dtype)
                self.assertEqual(expected.shape, actual.shape)
                self.assertEqual(expected.tobytes(), actual.tobytes())
        self.assertEqual(original, a.tobytes())

    def test_signed_zeros_subnormals_and_binade_boundaries(self):
        info = np.finfo(np.float64)
        powers = np.ldexp(np.ones(2046), np.arange(-1022, 1024))
        positive = np.concatenate(([0., info.smallest_subnormal, info.max], powers,
                                   np.nextafter(powers, 0.), np.nextafter(powers, np.inf)))
        self.assert_matches_nextafter(np.concatenate((positive, -positive)))

    def test_strides_and_fallbacks(self):
        data = np.random.default_rng(42).standard_normal((128, 128))
        for size in (2047, 2048, 524288, 524289):
            self.assert_matches_nextafter(np.resize(data, size))
        self.assert_matches_nextafter(data.T)
        self.assert_matches_nextafter(data[::-1, ::2])
        self.assert_matches_nextafter(data.astype(np.float32))
        self.assert_matches_nextafter(data.astype(">f8"))
        self.assert_matches_nextafter(data[0])
        self.assert_matches_nextafter(np.broadcast_to(-0., (2048,)))
        self.assert_matches_nextafter(np.broadcast_to(0., (2048,)))
        data[0, :3] = [-np.inf, np.inf, np.nan]
        self.assert_matches_nextafter(data)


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

    def test_equal_yz_share_only_the_middle_factor(self):
        from unittest.mock import patch

        # The first and last nodes differ in x. Keep another pair with the
        # same z between them so the grouping cannot assume adjacent nodes.
        x = np.array([[.125, .25, .375], [.25, .125, .375], [.0625, .25, .375]])
        maps = vr.pkd_index_maps("tetra", self.idx)
        exact = [[vr.Fraction(t) for t in row] for row in x]
        exact[-1][1] += vr.Fraction(1, 2 ** 80)
        for cq, pairs in ((None, 2), (exact, 3)):
            for order in range(3):
                with patch.object(vr, "_tetra_jacobi", wraps=vr._tetra_jacobi) as jacobi:
                    vr._tab_cache.clear()
                    got = vr.pkd_factor_tables("tetra", 8, self.idx, maps, x, cq, order)
                # Odd alpha occurs only for the middle factor.
                self.assertEqual(sum(call.args[0] % 2 for call in jacobi.call_args_list),
                                 pairs * len(maps["h_degrees"]))
                singles = [vr.pkd_factor_tables("tetra", 8, self.idx, maps, x[i:i + 1],
                                                None if cq is None else cq[i:i + 1], order)
                           for i in range(len(x))]
                for key in got:
                    for side in range(2):
                        expected = np.concatenate([t[key][side] for t in singles], axis=1)
                        self.assertEqual(got[key][side].tobytes(), expected.tobytes())

    def test_shared_box_arguments_preserve_directional_radii(self):
        from unittest.mock import patch

        x = np.full((8, 3), .125)
        x[:, 0] = np.arange(8) / 32
        cr = np.full_like(x, 1e-13)
        cr[:, 0] *= np.arange(1, 9)
        cr[3, 1] *= 2
        cr[5, 2] *= 2
        crb = np.full_like(x, 1e-12)
        crb[6, 2] *= 2
        maps = vr.pkd_index_maps("tetra", self.idx)
        with patch.object(vr, "homog_jacobi_box", wraps=vr.homog_jacobi_box) as box:
            r2, r3 = vr.pkd_remainders("tetra", 8, self.idx, maps, x, cr, crb)
        # One Q per point, four distinct H boxes and three distinct R boxes.
        self.assertEqual([len(c.args[1][0]) for c in box.call_args_list], [8, 4, 3])
        for i in range(len(x)):
            block = slice(i, i + 1)
            v, grad = vr.pkd_remainders("tetra", 8, self.idx, maps, x[block], cr[block], crb[block])
            for grouped, single in zip([r2] + r3, [v] + grad):
                self.assertEqual(grouped[:, block].tobytes(), single.tobytes())

    def test_sparse_box_matches_dense(self):
        rad = np.full_like(self.x, 1e-13)
        dense = vr.full_indices(3, 8)
        rows = [dense.index(a) for a in self.idx]

        def evaluate(idx):
            par = SimpleNamespace(dom="tetra", idx=idx)
            val, grad = vr.pkd_enclosure(par, 8, self.x, rad, True)
            return np.array([val] + grad)

        np.testing.assert_array_equal(evaluate(self.idx), evaluate(dense)[:, :, rows])

    def test_tiled_taylor_and_point_endpoints(self):
        from unittest.mock import patch

        par = SimpleNamespace(dom="tetra", idx=self.idx)
        cq = [[vr.Fraction(x) + vr.Fraction(1, 2 ** 90) for x in row] for row in self.x]
        for radius, grad, exact in [(0, False, None), (0, True, None),
                                    (1e-13, True, None), (1e-13, True, cq)]:
            cr = np.full_like(self.x, radius)
            args = par, 8, self.x, cr, grad, exact, cr + 1e-18 if exact else None
            expected, gradients = vr.pkd_enclosure(*args)
            # Five basis rows in tiles of two, including a one-row tail.
            with patch.object(vr, "PKD_TILE_PAIRS", 2 * len(self.x)):
                actual, tiled_gradients = vr.pkd_enclosure(*args)
            np.testing.assert_array_equal([actual] + tiled_gradients, [expected] + gradients)

    def test_unequal_jacobi_family_lengths(self):
        a = (self.x[:, 0] - 1e-12, self.x[:, 0] + 1e-12)
        s = (1 - self.x[:, 2] - 1e-12, 1 - self.x[:, 2] + 1e-12)
        limits = np.array([10, 8, 8, 3, 1, 0])
        alphas = np.array([1., 9., 7., 17., 21., 23.])
        for partials in (False, True):
            batch = vr.homog_jacobi_box(alphas[:, None], a, s, 10, partials, limits)
            for degree in range(2, 11):
                self.assertEqual(len(batch[0, 0][degree][0]), np.count_nonzero(limits >= degree))
            for row, (alpha, limit) in enumerate(zip(alphas, limits)):
                scalar = vr.homog_jacobi_box(int(alpha), a, s, int(limit), partials)
                for order, values in batch.items():
                    for degree in range(limit + 1):
                        for side in (0, 1):
                            self.assertEqual(values[degree][side][row].tobytes(),
                                             scalar[order][degree][side].tobytes())

    def test_batched_derivatives_match_scalar(self):
        a = (self.x[:, 0] - 1e-12, self.x[:, 0] + 1e-12)
        unit = (np.ones(3), np.ones(3))
        for alphas in ([2], [2, 4, 18]):
            batch = vr.homog_jacobi_box(np.array(alphas, dtype=float)[:, None], a, unit, 8, False)
            for row, alpha in enumerate(alphas):
                scalar = vr.homog_jacobi_box(alpha, a, unit, 8)
                for order, values in batch.items():
                    np.testing.assert_array_equal(np.array(values)[:, :, row], scalar[order])


class TriangleMarkovRemainders(unittest.TestCase):
    @staticmethod
    def jacobi_on_unit_interval(n, alpha, beta, y):
        """Independent exact binomial expansion of P_n^(alpha,beta)(2y-1)."""
        from math import comb
        return sum((comb(n + alpha, j) * comb(n + beta, n - j)
                    * (y - 1) ** (n - j) * y ** j for j in range(n + 1)), vr.Fraction())

    def jacobi_derivative(self, n, alpha, order, y):
        from math import prod
        return (prod(n + alpha + k for k in range(1, order + 1))
                * self.jacobi_on_unit_interval(n - order, alpha + order, order, y))

    def test_degree_200_endpoint_and_perturbed_box(self):
        # psi_0,200(x,y) = P_200^(1,0)(2y-1), the catastrophic recurrence
        # at A=-1, S=1. The exact third derivative in A is ~1.37e12,
        # but ordinary outward interval recurrence gives >1e60 even there.
        from unittest.mock import patch
        F = vr.Fraction
        idx = [(0, 200)]
        x = np.array([[0., 0.]])
        cr = np.array([[2.0 ** -40, 2.0 ** -41]])
        old = vr.homog_jacobi_box(1, (np.array([-1.]), np.array([-1.])),
                                  (np.ones(1), np.ones(1)), 200, s_partials=False)
        exact = abs(self.jacobi_derivative(200, 1, 3, F(0))) / 8
        self.assertEqual(exact, F(1373360650200))
        self.assertGreater(float(vr.absb(old[(3, 0)][200])[0]), 1e60)
        with patch.object(vr, "homog_jacobi_box", side_effect=AssertionError("unstable recurrence")):
            r2, r3 = vr.pkd_remainders("triangle", 200, idx, vr.pkd_index_maps("triangle", idx), x, cr)
            val, grad = vr.pkd_enclosure(SimpleNamespace(dom="triangle", idx=idx), 200, x, cr, True)
        ry = F(float(cr[0, 1]))
        # NumPy integer indices must not overflow the integer k**8 bound.
        n2, n3 = vr.triangle_markov_remainders(np.array(idx, dtype=np.int64), x, cr, cr)
        np.testing.assert_array_equal(n2, r2)
        np.testing.assert_array_equal(n3[0], r3[0])
        self.assertLess(float(r3[1][0, 0]), 0.01)
        for y in (-ry, F(0), ry):
            v = self.jacobi_derivative(200, 1, 0, y)
            dy = self.jacobi_derivative(200, 1, 1, y)
            dyy = self.jacobi_derivative(200, 1, 2, y)
            dyyy = self.jacobi_derivative(200, 1, 3, y)
            self.assertLessEqual(abs(dyy) * ry ** 2, F(float(r2[0, 0])))
            self.assertLessEqual(abs(dyyy) * ry ** 2, F(float(r3[1][0, 0])))
            self.assertLessEqual(F(float(val[0][0, 0])), v)
            self.assertLessEqual(v, F(float(val[1][0, 0])))
            self.assertLessEqual(F(float(grad[1][0][0, 0])), dy)
            self.assertLessEqual(dy, F(float(grad[1][1][0, 0])))

    def test_high_degree_mixed_pkd_factors_at_box_corners(self):
        from math import comb
        from itertools import product
        F = vr.Fraction
        idx = [(100, 100)]
        x = np.array([[.25, .75]])  # on the third edge (x+y=1)
        cr = np.array([[2.0 ** -41, 2.0 ** -42]])
        val, grad = vr.pkd_enclosure(SimpleNamespace(dom="triangle", idx=idx), 200, x, cr, True)
        rx, ry = map(F, cr[0])
        for sx, sy in product((-1, 1), repeat=2):
            X, Y = F(1, 4) + sx * rx, F(3, 4) + sy * ry
            u, v = X + Y - 1, X
            q = sum((comb(100, k) ** 2 * u ** (100-k) * v ** k for k in range(101)), F())
            qu = sum((comb(100, k) ** 2 * (100-k) * u ** (99-k) * v ** k for k in range(100)), F())
            qv = sum((comb(100, k) ** 2 * k * u ** (100-k) * v ** (k-1) for k in range(1, 101)), F())
            r = self.jacobi_derivative(100, 201, 0, Y)
            ry0 = self.jacobi_derivative(100, 201, 1, Y)
            exact = [q*r, (qu+qv)*r, qu*r+q*ry0]
            for bound, truth in zip([val, *grad], exact):
                self.assertLessEqual(F(float(bound[0][0, 0])), truth)
                self.assertLessEqual(truth, F(float(bound[1][0, 0])))

    def test_low_degree_exact_derivatives_against_both_bounds(self):
        # psi_1,2 = (2x+y-1)*(21y**2-12y+1).
        from itertools import product
        from unittest.mock import patch
        F = vr.Fraction
        idx = [(1, 2), (1, 0), (0, 0)]
        x = np.array([[.25, .25]])
        cr = np.array([[2.0 ** -6, 2.0 ** -7]])
        markov = vr.triangle_markov_remainders(idx, x, cr, cr)
        with patch.object(vr, "triangle_markov_remainders", side_effect=AssertionError("low-degree path changed")):
            recurrence = vr.pkd_remainders("triangle", 3, idx, vr.pkd_index_maps("triangle", idx), x, cr)
        rx, ry = map(F, cr[0])
        for (sx, sy), (hx, hy) in product(product((-1, 1), repeat=2), repeat=2):
            px, py = F(1, 4) + sx * rx, F(1, 4) + sy * ry
            hx, hy = hx * rx, hy * ry
            d2 = 2 * hx * hy * (84 * py - 24) + hy ** 2 * (84 * px + 126 * py - 66)
            d3x = 84 * hy ** 2
            d3y = 168 * hx * hy + 126 * hy ** 2
            for r2, r3 in (markov, recurrence):
                self.assertLessEqual(abs(d2), F(float(r2[0, 0])))
                self.assertLessEqual(abs(d3x), F(float(r3[0][0, 0])))
                self.assertLessEqual(abs(d3y), F(float(r3[1][0, 0])))
        np.testing.assert_array_equal(markov[0][1:], 0.)
        np.testing.assert_array_equal(markov[1][0][1:], 0.)

    def test_guard_rejects_exterior_or_inconsistent_boxes(self):
        idx = [(0, 200)]
        r = np.array([[2.0 ** -40, 2.0 ** -40]])
        self.assertIsNone(vr.triangle_markov_remainders(idx, np.array([[-1e-5, .2]]), r, r))
        self.assertIsNone(vr.triangle_markov_remainders(idx, np.array([[.5, .50001]]), r, r))
        self.assertIsNone(vr.triangle_markov_remainders(idx, np.array([[.2, .2]]), r, r / 2))
        # All barycentric coordinates of the entire expanded centre box,
        # not just the centre, must satisfy the guard.
        self.assertIsNone(vr.triangle_markov_remainders(idx, np.array([[0., 0.]]), r, r * 2.0 ** 20))


class CertifiedJacobi(unittest.TestCase):
    def assert_same_floats(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for row, ref in zip(actual, expected):
            if ref is None:
                self.assertIsNone(row)
            else:
                self.assertEqual(row, ref)
                # Compare the sign of zero as well.
                self.assertEqual(np.array(row, dtype=float).tobytes(), np.array(ref, dtype=float).tobytes())

    def test_degree_57_all_orders_and_normalization(self):
        from fractions import Fraction
        from unittest.mock import patch

        # The second family requires power-of-two normalization. Exercise
        # all derivatives and the sparse tables used for selected moments.
        for alpha, a, s in ((116, -.234, 1.), (7, .0541, .0654), (0, -.11, .25)):
            for order in range(3):
                for partials in (False, True):
                    for degrees in (None, [0, 1, 2, 5, 6, 25, 57]):
                        args = alpha, Fraction(a), Fraction(s), 57, partials, order, degrees
                        expected = vr.homog_jacobi_int(*args)
                        with patch.object(vr, "homog_jacobi_int", side_effect=AssertionError):
                            self.assert_same_floats(vr._tetra_jacobi(*args), expected)

    def test_ambiguous_rounding_and_out_of_range_fall_back(self):
        from fractions import Fraction
        from unittest.mock import patch

        # Odd Legendre values at zero vanish exactly. Above the degrees
        # that fit the fixed grid, their two error endpoints disagree.
        almost_one = Fraction(1) - Fraction(1, 2 ** 53)
        for a, s in ((0, almost_one), (0, 0), (1, -1), (0, Fraction(1, 2 ** 20))):
            args = 0, Fraction(a), Fraction(s), 57
            expected = vr.homog_jacobi_int(*args)
            with patch.object(vr, "homog_jacobi_int", wraps=vr.homog_jacobi_int) as exact:
                self.assert_same_floats(vr._tetra_jacobi(*args), expected)
                exact.assert_called_once()

    def test_precision_and_degree_limits(self):
        from fractions import Fraction

        for n in (7, 8, 57, 72, 73):
            for e in (53, 95, 96):
                a = Fraction(1, 2 ** e) - Fraction(3, 8)
                for alpha in (0, 39, 146):
                    args = alpha, a, Fraction(1, 2), n
                    self.assert_same_floats(vr._tetra_jacobi(*args), vr.homog_jacobi_int(*args))


class InvariantEquationTests(unittest.TestCase):
    def test_accumulation_matches_separate_columns(self):
        from itertools import permutations

        for dom, d in (("triangle", 2), ("tetra", 3)):
            idx = vr.full_indices(d, 6)
            lam = np.random.default_rng(42).dirichlet(np.ones(d + 1), size=31)
            expected = np.zeros((len(lam), len(idx)))
            combined = np.zeros_like(expected, order="F")
            for perm in permutations(range(d + 1)):
                points = lam[:, perm[1:]]
                expected += vr.pkd_float(dom, 6, idx, points)
                vr.pkd_float(dom, 6, idx, points, add_to=combined)
            np.testing.assert_array_equal(combined, expected)

    def test_pivoting_keeps_inputs_and_selects_independent_columns(self):
        cols = np.array([[2., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 3.]])
        original = cols.copy()
        self.assertEqual(vr.choose_equations_pivoted(cols, range(4), 3), [0, 2, 3])
        np.testing.assert_array_equal(cols, original)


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


class ExactCentreSums(unittest.TestCase):
    def test_grouped_integer_sums_match_direct_products(self):
        # Nonconsecutive equal coordinates, a shared (y,z) pair, a boundary
        # point, and signed weights. Use unsorted sparse moment indices.
        points = [(2, 5, 1), (0, 0, 16), (4, 3, 1), (1, 5, 1), (0, 5, 7)]
        weights = [3, 7, -4, 1, -3]
        n, one = 7, 16
        for dom, d in (("tetra", 3), ("triangle", 2)):
            idx = vr.full_indices(d, n)[::-3]
            xi = [row[:d] for row in points]
            job = dom, n, idx, xi, weights, one
            actual = vr._exact_centre_sums(job)[0]
            direct = [0] * len(idx)
            for x, w in zip(xi, weights):
                for row, degrees in enumerate(idx):
                    term = w
                    for c, degree in enumerate(degrees):
                        alpha = 2 * sum(degrees[:c]) + c
                        scale = one - sum(x[c + 1:])
                        g, _ = vr.homog_jacobi_raw(alpha, 2 * x[c] - scale, scale, degree)
                        term *= g[degree]
                    direct[row] += term
            self.assertEqual(actual, direct)


class HomogeneousDerivatives(unittest.TestCase):
    def test_scale_derivatives_by_exact_expansion(self):
        from fractions import Fraction
        from math import comb

        # Independent binomial expansion in u=(A-S)/2, v=(A+S)/2.
        for alpha in (0, 7):
            for a, s in ((3, 5), (0, 0), (1, -3), (-5, 5), (1, 1), (-7, 8), (0, 8), (16, 8)):
                A, S = Fraction(a, 16), Fraction(s, 8)
                u, v = (A - S) / 2, (A + S) / 2
                result = vr.homog_jacobi_int(alpha, A, S, 10)
                for m in range(11):
                    def partial(p, q):
                        return sum((comb(m + alpha, j) * comb(m, j)
                                    * comb(m - j, p) * comb(j, q)
                                    * u ** (m - j - p) * v ** (j - q)
                                    for j in range(q, m - p + 1)), Fraction())

                    du, dv = partial(1, 0), partial(0, 1)
                    duu, duv, dvv = 2 * partial(2, 0), partial(1, 1), 2 * partial(0, 2)
                    expected = [partial(0, 0), (du + dv) / 2, (dv - du) / 2,
                                (duu + 2 * duv + dvv) / 4, (dvv - duu) / 4,
                                (duu - 2 * duv + dvv) / 4]
                    self.assertEqual([row[m] for row in result], list(map(float, expected)))


class PivotWorkspace(unittest.TestCase):
    def test_householder_strided_tail(self):
        from unittest.mock import patch

        rng = np.random.default_rng(42)
        h, tau = np.linalg.qr(rng.normal(size=(17, 10)), mode="raw")
        original = rng.normal(size=(17, 14))
        expected = original.copy()
        for i in range(len(tau) - 1, -1, -1):
            v = h[i, i:].copy()
            v[0] = 1.0
            block = expected[i:, ::2]
            block -= np.outer(tau[i] * v, v @ block)

        actual = original.copy()
        columns = actual[:, ::2]
        with patch.object(vr, "OUTER_TILE_ENTRIES", 22):
            self.assertEqual(vr._outer_workspace(columns).shape, (3, 7))
            self.assertIs(vr.householder_apply(h, tau, columns), columns)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_pivot_updates_match_full_outer_products(self):
        from unittest.mock import patch

        rng = np.random.default_rng(123)
        J = rng.normal(size=(9, 15))
        J[:, 7] = J[:, 2]
        updates = []

        def full(A, x, y, work):
            A -= np.outer(x, y)
            updates.append(A.tobytes())

        with patch.object(vr, "_subtract_outer", full):
            expected = vr.pivot_columns(J, len(J))
        self.assertEqual(len(updates), J.shape[1])
        tiled = vr._subtract_outer

        def compare(A, x, y, work):
            self.assertEqual(len(work), 1)
            tiled(A, x, y, work)
            self.assertEqual(A.tobytes(), updates.pop(0))

        # A single row can be wider than the budget in both stages.
        with patch.object(vr, "OUTER_TILE_ENTRIES", 3), patch.object(vr, "_subtract_outer", compare):
            np.testing.assert_array_equal(vr.pivot_columns(J, len(J)), expected)
        self.assertEqual(updates, [])


class JacobianAssembly(unittest.TestCase):
    def test_initial_residual_matches_separate_pass(self):
        from unittest.mock import patch

        # A shared weight, a negative weight, a constraint and a short last block.
        u = np.array([0.1, -0.02, 0.125, 0.25, 0.375])
        idx = [(0, 0, 0), (3, 0, 1), (0, 2, 1), (2, 1, 0)]
        par = vr.Param("tetra", "sym", u, [0, 0, 1],
                       [[2, 3, 4], [3, 4, 2], [4, 2, -1]], np.ones((3, 3)),
                       np.zeros((3, 3)), idx, cons=[[(2, 1), (3, 2), (4, 1)]])
        exact = vr.exact_integrals("tetra", idx)
        with patch.object(vr, "EXACT_PAIRS", 0), patch.object(vr, "POINT_BLOCK", 2):
            expected = vr.centre_residual(par, 4, u, exact)
            with patch.object(vr, "residual", side_effect=AssertionError):
                vr.refine(par, 4, exact, steps=0)
        centre, mid, rad = par.centre_enc
        self.assertEqual(centre.tobytes(), u.tobytes())
        self.assertEqual(mid.tobytes(), expected[0].tobytes())
        self.assertEqual(rad.tobytes(), expected[1].tobytes())

    def test_weight_correction_invalidates_initial_residual(self):
        from unittest.mock import patch

        par = vr.Param("tetra", "sym", [0.1], [0], [[-1] * 3], [[0.] * 3],
                       [[.25] * 3], [(0, 0, 0)])
        exact = vr.exact_integrals("tetra", par.idx)
        with patch.object(vr, "EXACT_PAIRS", 0):
            vr.refine(par, 1, exact, steps=1)
            self.assertNotEqual(par.u0[0], 0.1)
            self.assertIsNone(par.centre_enc)
            with patch.object(vr, "residual", wraps=vr.residual) as evaluate:
                self.assertTrue(vr.krawczyk(par, 1, exact)["proved"])
                evaluate.assert_called_once()

    def test_midpoint_only_with_shared_columns_and_constraints(self):
        from unittest.mock import patch

        # The same parameters appear on both sides of a point-block boundary.
        u = np.array([0.1, 0.125, 0.25, 0.375])
        par = vr.Param("tetra", "sym", u, [0, 0, 0],
                       [[1, 2, 3], [2, 3, 1], [3, 1, -1]], np.ones((3, 3)),
                       np.zeros((3, 3)), vr.full_indices(3, 4),
                       cons=[[(1, 1), (2, 2), (3, 1)]])
        with patch.object(vr, "POINT_BLOCK", 2):
            for radius in (0, 1e-12):
                ru = np.full_like(u, radius)
                mid, rad = vr.jacobian(par, 4, u, ru)
                only, omitted = vr.jacobian(par, 4, u, ru, midpoint_only=True)
                self.assertIsNone(omitted)
                self.assertEqual(mid.tobytes(), only.tobytes())
                np.testing.assert_array_equal(mid[-1], [0, 1, 2, 1])
                np.testing.assert_array_equal(rad[-1], np.zeros(4))
                self.assertTrue(np.all(rad[:-1] > 0))


class StoredProducts(unittest.TestCase):
    def test_partial_last_tile_preserves_midpoints_and_radii(self):
        from unittest.mock import patch

        x = np.random.default_rng(42).random((17, 4)) / 4
        ids = np.arange(x.size).reshape(x.shape)
        idx = vr.full_indices(3, 5)
        par = vr.Param("tetra", "stored", x.ravel(), ids[:, 0], ids[:, 1:],
                       np.ones((17, 3)), np.zeros((17, 3)), idx)
        args = par, 5, par.u0, np.full(x.size, 1e-16), vr.exact_integrals("tetra", idx)
        whole = vr.stored_residual(*args)
        with patch.object(vr, "STORED_TILE_PAIRS", 5 * len(x)):
            tiled = vr.stored_residual(*args)
        np.testing.assert_array_equal(tiled, whole)


class ParallelEnclosures(unittest.TestCase):
    def test_order_and_endpoints_with_short_last_block(self):
        from unittest.mock import patch

        x = np.random.default_rng(42).random((137, 3)) / 4
        radii = np.full_like(x, 1e-13)
        par = SimpleNamespace(dom="tetra", mode="sym", idx=vr.full_indices(3, 6))

        def evaluate(jobs):
            with patch.object(vr, "JOBS", jobs), patch.object(vr, "POINT_BLOCK", 128):
                return list(vr.enclosure_blocks(par, 6, x, radii, True))

        serial, parallel = evaluate(1), evaluate(2)
        self.assertEqual([(s, e) for s, e, _ in parallel], [(0, 128), (128, 137)])
        for (_, _, (values, grads)), (_, _, (other, other_grads)) in zip(serial, parallel):
            np.testing.assert_array_equal([values] + grads, [other] + other_grads)


class SimplexDoubleWordBudget(unittest.TestCase):
    def test_default_override_and_invalid_budget(self):
        import subprocess

        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "tools"))
        command = [sys.executable, "-c", "import verify_rigorous as vr; print(vr.SIMPLEX_DW_PAIRS)"]
        env.pop("VR_SIMPLEX_DW_PAIRS", None)
        result = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), "None")
        for budget in (0, 100_962_688):
            env["VR_SIMPLEX_DW_PAIRS"] = str(budget)
            result = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout.strip(), str(budget))
        env["VR_SIMPLEX_DW_PAIRS"] = "-1"
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("VR_SIMPLEX_DW_PAIRS must be nonnegative", result.stderr)

    def test_large_tetrahedra_admitted_with_ram_not_pair_cap(self):
        from unittest.mock import patch

        sys.path.insert(0, os.path.join(ROOT, "code"))
        import search_memory

        for degree, points, invariants in ((79, 22578, 7398), (81, 24208, 7959)):
            # Count A4-invariant polynomials independently from the Hilbert
            # series; one linear barycentric constraint for each free orbit.
            count = sum(1 for extra in (0, 6)
                        for i in range(degree // 2 + 1)
                        for j in range(degree // 3 + 1)
                        for k in range(degree // 4 + 1)
                        if 2*i + 3*j + 4*k + extra <= degree)
            self.assertEqual(count, invariants)
            self.assertGreater(invariants * points, 150_000_000)
            orbits = (points + 11) // 12
            par = SimpleNamespace(dom="tetra", mode="sym", idx=range(invariants),
                                  cons=range(orbits), const=range(points),
                                  u0=np.ones(5 * orbits))
            with patch.object(vr, "JOBS", 4), patch.object(vr, "SIMPLEX_DW_PAIRS", None):
                # The helper halves physical RAM (including container limits).
                with patch.object(search_memory, "available_ram_bytes", return_value=16 << 30):
                    self.assertEqual(vr.simplex_dw_retry_jobs(par, degree), 4)
                    with patch.object(vr, "SIMPLEX_DW_PAIRS", 150_000_000):
                        self.assertEqual(vr.simplex_dw_retry_jobs(par, degree), 0)
                with patch.object(search_memory, "available_ram_bytes", return_value=4 << 30):
                    self.assertEqual(vr.simplex_dw_retry_jobs(par, degree), 0)
                    # Explicit work budget cannot bypass the RAM guard.
                    with patch.object(vr, "SIMPLEX_DW_PAIRS", 1_000_000_000):
                        self.assertEqual(vr.simplex_dw_retry_jobs(par, degree), 0)
                if degree == 79:
                    with patch.object(search_memory, "available_ram_bytes", return_value=10 << 30):
                        self.assertEqual(vr.simplex_dw_retry_jobs(par, degree), 1)

    def test_memory_is_checked_again_after_float_failure(self):
        from fractions import Fraction
        from unittest.mock import patch

        sys.path.insert(0, os.path.join(ROOT, "code"))
        import search_memory

        args = "tetra", 1, [[.25] * 3], [1 / 6], [[Fraction(1, 4)] * 3], 0.
        with patch.object(search_memory, "available_ram_bytes", side_effect=[16 << 30, 0]), patch.object(vr, "SIMPLEX_DW_PAIRS", None), patch.object(vr, "krawczyk", return_value=dict(proved=False, reason="test float miss", kratio=2.)), patch.object(vr, "refine_low") as retry:
            result = vr.prove(*args)
        retry.assert_not_called()
        self.assertFalse(result["proved"])
        self.assertIn("available-memory budget", result["reason"])

    def test_existing_centroid_proof_unchanged(self):
        from fractions import Fraction
        from unittest.mock import patch

        args = "tetra", 1, [[.25] * 3], [1 / 6], [[Fraction(1, 4)] * 3], 0.
        with patch.object(vr, "SIMPLEX_DW_PAIRS", 100_000_000):
            old = vr.prove(*args)
        with patch.object(vr, "SIMPLEX_DW_PAIRS", None):
            new = vr.prove(*args)
        self.assertTrue(old["proved"])
        self.assertEqual(old, new)

    def test_only_failed_float_pass_at_or_under_budget_retries(self):
        from fractions import Fraction
        from unittest.mock import patch

        sys.path.insert(0, os.path.join(ROOT, "code"))
        import search_memory

        args = "tetra", 1, [[.25] * 3], [1 / 6], [[Fraction(1, 4)] * 3], 0.
        actual_krawczyk = vr.krawczyk
        for budget, retries in ((0, False), (1, True)):
            calls = []

            def first_failure(*args, **kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    # Test scheduling only: simulate a failed float pass. Any proof of existence
                    # still comes from the real, unchanged Krawczyk and exact residual code.
                    return dict(proved=False, reason="test float pass miss", kratio=2.)
                return actual_krawczyk(*args, **kwargs)

            with patch.object(search_memory, "available_ram_bytes", return_value=16 << 30), patch.object(vr, "SIMPLEX_DW_PAIRS", budget), patch.object(vr, "krawczyk", side_effect=first_failure), patch.object(vr, "refine_low", wraps=vr.refine_low) as retry:
                result = vr.prove(*args)
            self.assertEqual(retry.called, retries)
            self.assertEqual(result["proved"], retries)
            if retries:
                self.assertTrue(result["proved"])
                self.assertIn("+dw-centre", result["mode"])


class TetraCentreReuse(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        self.par = SimpleNamespace(dom="tetra", mode="sym", idx=vr.full_indices(3, 6)[::-1])
        self.x = np.random.default_rng(42).random((137, 3)) / 4
        self.x[0] = [0., 0., 1.]
        for key, value in (("TETRA_CACHE_MIB", 1), ("POINT_BLOCK", 128), ("JOBS", 1)):
            setting = patch.object(vr, key, value)
            setting.start()
            self.addCleanup(setting.stop)
        self.cache = vr._TetraCentre(6, self.par.idx, len(self.x))

    def evaluate(self, x, radius, grad, cq=None):
        blocks = vr.enclosure_blocks(self.par, 6, x, np.full_like(x, radius), grad, cq)
        return [np.array([values] + grads).tobytes() for _, _, (values, grads) in blocks]

    def test_fill_and_reuse_across_worker_pools(self):
        from unittest.mock import patch

        passes = [(0., True), (0., False), (1e-13, True), (3e-13, True)]
        expected = [self.evaluate(self.x, r, grad) for r, grad in passes]
        self.par.tetra_centre = self.cache
        with patch.object(vr, "JOBS", 2):
            for (r, grad), ref in zip(passes, expected):
                self.assertEqual(self.evaluate(self.x, r, grad), ref)
                self.assertTrue(self.cache.ready)
        # Also read the two blocks in the parent, with no factor evaluation.
        with patch.object(vr, "_pkd_factor_tables", side_effect=AssertionError):
            self.assertEqual(self.evaluate(self.x, 0., False), expected[1])

    def test_changed_centres_and_exact_coordinates(self):
        from unittest.mock import patch

        moved = self.x.copy()
        moved[-1, 0] = np.nextafter(moved[-1, 0], np.inf)
        exact = [[vr.Fraction(t) for t in row] for row in moved]
        exact[2][1] += vr.Fraction(1, 2 ** 80)
        expected = self.evaluate(moved, 1e-13, True)
        expected_exact = self.evaluate(moved, 0., False, exact)
        self.par.tetra_centre = self.cache
        self.evaluate(self.x, 0., True)
        self.evaluate(moved, 0., False)
        self.assertEqual(self.evaluate(moved, 0., False, exact), expected_exact)
        with patch.object(vr, "_pkd_factor_tables", side_effect=AssertionError):
            self.assertEqual(self.evaluate(moved, 1e-13, True), expected)
        self.par.idx.reverse()
        actual = self.evaluate(moved, 0., True)
        del self.par.tetra_centre
        self.assertEqual(actual, self.evaluate(moved, 0., True))

    def test_proof_with_disabled_or_unavailable_storage(self):
        from fractions import Fraction
        from unittest.mock import patch

        # Force the large-rule path on the one-point centroid rule.
        args = "tetra", 1, [[.25] * 3], [1 / 6], [[Fraction(1, 4)] * 3], 0.
        with patch.object(vr, "EXACT_PAIRS", 0):
            with patch.object(vr, "TETRA_CACHE_MIB", 0), patch.object(vr, "_TetraCentre", side_effect=AssertionError):
                expected = vr.prove(*args)
            self.assertTrue(expected["proved"])
            self.assertEqual(vr.prove(*args), expected)
            with patch.object(vr, "_TetraCentre", side_effect=OSError) as allocate:
                self.assertEqual(vr.prove(*args), expected)
                allocate.assert_called_once()

    def test_budget_can_cover_only_a_prefix(self):
        x = np.tile(self.x, (4, 1))
        expected = self.evaluate(x, 0., False)
        cache = vr._TetraCentre(6, self.par.idx, len(x))
        self.assertTrue(0 < cache.points < len(x))
        self.assertEqual(cache.points % vr.POINT_BLOCK, 0)
        self.assertLessEqual(len(cache.data) * 8, 1 << 20)
        self.par.tetra_centre = cache
        self.evaluate(x, 0., True)
        self.assertEqual(self.evaluate(x, 0., False), expected)

    def test_partial_fill_is_never_published(self):
        expected = self.evaluate(self.x, 1e-13, True)
        self.par.tetra_centre = self.cache
        blocks = vr.enclosure_blocks(self.par, 6, self.x, np.zeros_like(self.x), True)
        next(blocks)
        blocks.close()
        self.assertFalse(self.cache.ready)
        self.assertEqual(self.evaluate(self.x, 1e-13, True), expected)


class NodeDeviation(unittest.TestCase):
    def test_outside_window_can_be_closer(self):
        points = [[0.0, 0.8], [0.2, 0.0], [-0.3, 0.0]]
        for sign in (-1, 1):
            X = np.array(points) * sign
            self.assertEqual(vr.node_deviation(X, np.zeros((1, 2)), 0.1), 0.2)

    def test_matches_full_scan(self):
        rng = np.random.default_rng(42)
        for d in (1, 2, 3):
            X = rng.uniform(-1, 1, (100, d))
            X[:10, 0] = 0.5
            for centres in (X, np.nextafter(X, np.inf), rng.uniform(-2, 2, (32, d))):
                expected = max(np.min(np.max(np.abs(X - c), axis=1)) for c in centres)
                for tol in (0., 1e-9, 0.2, 4.):
                    self.assertEqual(vr.node_deviation(X.tolist(), centres, tol), expected)


class NegativeWeightQuality(unittest.TestCase):
    def test_tetra_degree_3_five_point_ni_rule_is_proven_ni(self):
        import json
        import tempfile

        rule = {
            "id": "CA-T3-03-5-NI-MPCNI",
            "family": "minimal_pointcount_for_degree_n_NI",
            "domain": "tetra",
            "dimension": 3,
            "degree": 3,
            "points": 5,
            "quality": "NI",
            "status": "proposed",
            "nodes": [
                [0.25, 0.25, 0.25, -2.0 / 15.0],
                [0.5, 1.0 / 6.0, 1.0 / 6.0, 3.0 / 40.0],
                [1.0 / 6.0, 0.5, 1.0 / 6.0, 3.0 / 40.0],
                [1.0 / 6.0, 1.0 / 6.0, 0.5, 3.0 / 40.0],
                [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 3.0 / 40.0],
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "CA-T3-03-5-NI-MPCNI.json")
            with open(path, "w", encoding="utf8") as fh:
                json.dump(rule, fh)
            res = vr.check_rule(path)
        ok1, ok2 = vr.verdict(res)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertEqual(res["stored"]["quality_exact"], "NI")
        self.assertFalse(res["exist"]["pos"])
        self.assertTrue(res["exist"]["neg"])
        self.assertNotIn("inside", res["exist"])
        self.assertEqual(res["exist"]["quality_proved"], "NI")

    def test_square_degree_1_no_rule_is_proven_no(self):
        import json
        import tempfile

        # Degree-1 square rule on [-1, 1]^2 (area 4):
        # origin weight -2, symmetric pair at (+-1.2, 0) each with weight +3 -> sum = 4, odd moments = 0.
        rule = {
            "id": "CA-C2-01-3-NO-MPCNO",
            "family": "minimal_pointcount_for_degree_n_NO",
            "domain": "square",
            "dimension": 2,
            "degree": 1,
            "points": 3,
            "quality": "NO",
            "status": "proposed",
            "nodes": [
                [0.0, 0.0, -2.0],
                [1.2, 0.0, 3.0],
                [-1.2, 0.0, 3.0],
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "CA-C2-01-3-NO-MPCNO.json")
            with open(path, "w", encoding="utf8") as fh:
                json.dump(rule, fh)
            res = vr.check_rule(path)
        ok1, ok2 = vr.verdict(res)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertEqual(res["stored"]["quality_exact"], "NO")
        self.assertFalse(res["exist"]["pos"])
        self.assertTrue(res["exist"]["neg"])
        self.assertEqual(res["exist"]["quality_proved"], "NO")

    def test_verdict_enforces_neg_and_ni_boundary_tolerance(self):
        base_st = {"res_ok": True, "quality_exact": "NI", "margin_exact": 0.1}
        base_ex = {"proved": True, "pos": False, "neg": True}
        self.assertEqual(vr.verdict({"quality": "NI", "stored": base_st, "exist": base_ex}), (True, True))
        # Missing rigorous negative-weight enclosure must fail existence verdict.
        self.assertEqual(
            vr.verdict({"quality": "NI", "stored": base_st, "exist": dict(base_ex, neg=False)}),
            (True, False),
        )
        # NI boundary rounding within 1e-12 is allowed on stored check (matching PI), worse is rejected.
        st_snap = {"res_ok": True, "quality_exact": "NO", "margin_exact": -1e-15}
        self.assertEqual(vr.verdict({"quality": "NI", "stored": st_snap, "exist": base_ex}), (True, True))
        st_far = {"res_ok": True, "quality_exact": "NO", "margin_exact": -1e-6}
        self.assertEqual(vr.verdict({"quality": "NI", "stored": st_far, "exist": base_ex}), (False, False))
        # NO requires both neg and outside.
        st_no = {"res_ok": True, "quality_exact": "NO", "margin_exact": -0.2}
        ex_no = {"proved": True, "pos": False, "neg": True}
        self.assertEqual(vr.verdict({"quality": "NO", "stored": st_no, "exist": ex_no}), (True, True))
        self.assertEqual(
            vr.verdict({"quality": "NO", "stored": st_no, "exist": dict(ex_no, neg=False)}),
            (True, False),
        )
        # Node location comes from the numerical check of the stored nodes: a stored NO rule whose nodes are
        # inside (margin >= -1e-12) is not NO.
        self.assertEqual(
            vr.verdict({"quality": "NO", "stored": dict(st_no, margin_exact=-1e-15), "exist": ex_no}),
            (True, False),
        )

    def test_newton_cotes_ni_rule_sets_neg_and_passes_verdict(self):
        nc_path = os.path.join(vr.ROOT, "rules", "literature", "1d", "interval", "sym", "newton_cotes_1722", "CA-C1-09-9-NI-NC.json")
        res = vr.check_rule(nc_path)
        ok1, ok2 = vr.verdict(res)
        self.assertTrue(ok1)
        self.assertTrue(ok2)
        self.assertFalse(res["exist"]["pos"])
        self.assertTrue(res["exist"]["neg"])
        self.assertEqual(res["exist"]["quality_proved"], "NI")


class DoubleWordCentreBox(unittest.TestCase):
    def test_low_part_lowers_the_exact_residual_and_the_box(self):
        import json
        path = os.path.join(vr.ROOT, "rules", "literature", "2d", "square", "sym", "diallo_worku_2026", "CA-C2-15-48-PI-DW.json")
        with open(path, encoding="utf8") as fh:
            nodes = json.load(fh)["nodes"]
        X = [p[:2] for p in nodes]
        W = [p[2] for p in nodes]
        par, _, _ = vr.sym_param("square", 15, X, W, zero_tol=0.0)
        exact = vr.exact_integrals("square", par.idx)
        vr.refine(par, 15, exact)
        before = float(np.max(np.abs(vr.centre_residual(par, 15, par.u0, exact)[0])))
        k0 = vr.krawczyk(par, 15, exact)
        vr.refine_low_box(par, 15, exact)
        after = float(np.max(np.abs(par.centre_enc[1])))
        self.assertLess(after, 1e-6 * before)
        k = vr.krawczyk(par, 15, exact)
        self.assertTrue(k["proved"])
        self.assertLess(k["r"], 1e-6 * k0["r"])
        self.assertTrue(np.all(np.abs(par.u_lo) <= np.spacing(np.abs(par.u0)) + 1e-300))


class PyramidExactCentreResidual(unittest.TestCase):
    def test_exact_residual_agrees_with_interval_residual(self):
        import glob
        import json
        from fractions import Fraction
        from rule_io import unpack_rule
        path = sorted(glob.glob(os.path.join(ROOT, "rules", "atlas", "asym", "PI", "pyramid", "CA-P3-10-*-PI-MPC.json")))[0]
        with open(path, encoding="utf8") as fh:
            r = unpack_rule(json.load(fh, parse_float=Fraction))
        Xq = [[Fraction(v) for v in p] for p in r["nodes"]]
        Wq = [Fraction(v) for v in r["weights"]]
        X = [[float(v) for v in p] for p in Xq]
        W = [float(v) for v in Wq]
        n = int(r["degree"])
        par = vr.full_param("pyramid", n, X, W, Xq, 0.0)
        par.pyramid_basis = True
        exact = vr.pyramid_basis_integrals(par.idx)
        u = par.u0
        fm, fr = vr.exact_centre_residual(par, n, u, exact)
        gm, gr = vr.residual(par, n, u, np.zeros(len(u)), exact)
        self.assertTrue(np.all(np.abs(fm - gm) <= fr + gr))
        # a double-word centre moves the residual by the Jacobian times the low part
        lo = np.full(len(u), 2.0 ** -60)
        hm, hr = vr.exact_centre_residual(par, n, u, exact, lo)
        self.assertLess(float(np.max(np.abs(hm - fm))), 1e-14)
        self.assertLess(float(np.max(fr)), 1e-15)


class SimplexCloseOrbitRegression(unittest.TestCase):
    @staticmethod
    def close_orbits():
        from fractions import Fraction as F
        from itertools import permutations
        # Exactly dyadic barycentrics, two 4-node orbits within the original
        # 1e-9 hash bin but resolvable by the finer proposal.
        a, b = F(1, 2**18), F(1, 2**18) + F(1, 2**34)
        Xq = [p[1:] for x in (a, b) for p in sorted(set(permutations((1-3*x, x, x, x))))]
        X = [list(map(float, p)) for p in Xq]
        W = [1/48] * len(X)
        return X, W, Xq

    def test_close_distinct_orbits_retry_bijective(self):
        from fractions import Fraction as F
        from itertools import permutations
        X, W, Xq = self.close_orbits()
        self.assertIsNone(vr._simplex_sym_param('tetra', 3, X, W, Xq, 1e-9, 0.0))
        par, dev, size = vr.simplex_sym_param('tetra', 3, X, W, Xq)
        self.assertEqual(size, 24)
        self.assertEqual(len(par.cons), 2)
        self.assertEqual(len(par.idx), 3)
        uq = [F(float(x)) for x in par.u0]
        self.assertTrue(all(sum(c*uq[k] for k,c in row) == 1 for row in par.cons))
        coords = vr.exact_coords(par, par.u0)
        self.assertEqual(sorted(map(tuple, coords)), sorted(map(tuple, Xq)))
        full = {(1-sum(p), *p) for p in coords}
        self.assertEqual(len(full), 8)
        self.assertTrue(all(tuple(q) in full for p in full for q in permutations(p)))
        self.assertLess(dev, 1e-15)

    def test_asymmetric_perturbation_not_full_group(self):
        from fractions import Fraction as F
        X, W, Xq = self.close_orbits()
        Xq[0] = tuple(x + F(1, 2**20)*(i+1) for i,x in enumerate(Xq[0]))
        X[0] = list(map(float, Xq[0]))
        sp = vr.simplex_sym_param('tetra', 3, X, W, Xq)
        self.assertTrue(sp is None or sp[2] < 24)
