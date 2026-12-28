"""Numerical parity tests. These evaluate fixed arrays without launching a search."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import atlas_kernels as kernels
import ball_symmetric_search as ball
import boundary_check
import family_checks
import cubature_atlas as atlas
import cubature_generic
import sbp_collocated as sbp
import tri_search


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def require_compiled(self, *dispatchers):
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
            from numba import config
            self.assertFalse(config.DISABLE_JIT)
            for dispatcher in dispatchers:
                self.assertTrue(getattr(dispatcher, "nopython_signatures", ()),
                                f"Numba kernel was not executed: {dispatcher}")

    def test_legendre_shapes_endpoints_and_derivatives(self):
        x = self.rng.uniform(-1, 1, (12, 31))[:, ::2]
        x[0, :3] = [-1, 0, 1]
        for degree in (0, 1, 18):
            for stable in (True, False):
                p, dp = kernels.legendre(x, degree, stable=stable, measure=2)
                np.testing.assert_array_equal(p, kernels.legendre(x, degree, derivative=False, measure=2))
                for k in range(degree + 1):
                    poly = np.polynomial.Legendre.basis(k) * np.sqrt((2 * k + 1) / 2)
                    np.testing.assert_allclose(p[k], poly(x), atol=1e-13)
                    np.testing.assert_allclose(dp[k], poly.deriv()(x), atol=1e-11)
        self.require_compiled(kernels._fill_fast)
        complex_x = x + 1e-25j
        values = kernels.legendre(complex_x, 18, derivative=False, measure=2)
        np.testing.assert_allclose(values.imag / 1e-25, dp, atol=1e-11)

    def test_collapsed_products_on_and_near_vertices(self):
        for domain in ("triangle", "prism", "pyramid", "tetra"):
            points = self.rng.dirichlet(np.ones(atlas.DIM[domain] + 1), 128)[:, 1:]
            points[0] = 0.0
            points[0, -1] = 1.0
            for degree in (0, 12):
                actual = atlas.raw(domain, degree, points)
                with patch.multiple(atlas, _NUMBA_PRODUCT=None, _NUMBA_TETRA=None):
                    expected = atlas.raw(domain, degree, points)
                np.testing.assert_allclose(actual, expected, atol=1e-14)
        self.require_compiled(atlas._NUMBA_PRODUCT, atlas._NUMBA_TETRA)

    def test_directional_jet(self):
        basis = cubature_generic.CubeBasis(2, 14)
        x, v = self.rng.uniform(-1, 1, (2, 64))
        actual = basis._legendre_1d_second_order_jet(x, v)
        with patch.object(cubature_generic, "_jet_fast", None):
            expected = basis._legendre_1d_second_order_jet(x, v)
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-13)
        self.require_compiled(cubature_generic._jet_fast)

    def test_simplex_order_and_gradients(self):
        for dim in (2, 3):
            bary = self.rng.dirichlet(np.ones(dim + 1), 68)
            bary[:dim + 1] = np.eye(dim + 1)
            values, grads, degrees = sbp._simplex_pkd_raw(dim, 8, bary)
            only, _, order = sbp._simplex_pkd_raw(dim, 8, bary, values_only=True)
            np.testing.assert_array_equal(order, degrees)
            np.testing.assert_allclose(only, values, atol=1e-13)
            with patch.multiple(sbp, _tetra_fast=None, _jacobi_fast=None, FAST_BASIS=False):
                v, g, d = sbp._simplex_pkd_raw(dim, 8, bary)
            np.testing.assert_array_equal(degrees, d)
            np.testing.assert_allclose(values, v, atol=1e-12)
            np.testing.assert_allclose(grads, g, atol=1e-11)
        self.require_compiled(sbp._jacobi_fast, sbp._tetra_fast)

    def test_box_and_distances(self):
        x = self.rng.uniform(-1, 1, (300, 3))
        basis = sbp.BoxInvariantBasis(3, 10)
        values, grads = basis.eval_and_grad(x)
        with patch.object(sbp, "_box_fast", None):
            v, g = basis.eval_and_grad(x)
        np.testing.assert_allclose(values, v, atol=1e-13)
        np.testing.assert_allclose(grads, g, atol=1e-12)
        with patch.object(sbp, "_distance_fast", None):
            distance = sbp.min_pair_distance(x)
        self.assertAlmostEqual(sbp.min_pair_distance(x), distance)
        x[-1] = x[0]
        self.assertEqual(sbp.min_pair_distance(x), 0)
        self.require_compiled(sbp._box_fast, sbp._distance_fast)

    def test_triangle_and_face_moments(self):
        pts = self.rng.dirichlet(np.ones(3), 180)[:, :2]
        pts[:3] = [[0, 0], [1, 0], [0, 1]]
        basis = tri_search.Basis(14)
        actual = basis.eval(*pts.T)
        with patch.object(tri_search, "_triangle_fast", None):
            expected = basis.eval(*pts.T)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        face = boundary_check._basis("simplex", 2, 19, pts)
        x, y = pts.T
        u = 2 * x / np.where(y == 1, 1, 1 - y) - 1
        for i, j in [(0, 19), (1, 4), (7, 11), (19, 0)]:
            row = i * (41 - i) // 2 + j
            factor = boundary_check._legendre(i, u) * (1 - y) ** i
            reference = factor * boundary_check._jacobi(j, 2 * i + 1, 2 * y - 1)
            np.testing.assert_allclose(face[row], reference, atol=1e-13)
        self.require_compiled(tri_search._triangle_fast, boundary_check._facet_kernel())

    def test_orbit_multiplicities_and_image_forces(self):
        exponents = ball.System(15).E
        for abc in ([0., 0., 0.], [.4, .4, 0.], [.2, .4, .6]):
            actual = ball.orbit_sums(abc, "abc", exponents)
            with patch.object(ball, "_orbit_fast", None):
                expected = ball.orbit_sums(abc, "abc", exponents)
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, atol=1e-14)
        points = self.rng.normal(size=(64, 4))
        images = np.vstack([points, -points])
        diff = points[:, None] - images[None, :]
        d2 = np.maximum((diff ** 2).sum(-1), 1e-12)
        np.fill_diagonal(d2, np.inf)
        expected = np.einsum("ij,ijk->ik", d2 ** (-2.5), diff)
        force = kernels.repulsion or kernels._repulsion
        np.testing.assert_allclose(force(points, images), expected, atol=1e-12, rtol=1e-12)
        self.require_compiled(ball._orbit_fast, kernels.repulsion)

    def test_family_checker_kernels(self):
        # Large, real-valued formula/checker inputs exercise both cached
        # dispatchers without running any numerical rule search.
        x, w = np.polynomial.legendre.leggauss(128)
        order = np.arange(len(x), dtype=np.int64)
        points = x[:, None]
        self.assertTrue(family_checks.distinct(order, points))
        self.assertAlmostEqual(family_checks.legendre_error(x, w, 255),
                               family_checks._legendre_error(x, w, 255), places=13)
        self.require_compiled(family_checks.distinct, family_checks.legendre_error)

