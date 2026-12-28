"""Parity of production generic-search kernels, including real nopython dispatch."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
import cubature_atlas as atlas
import cubature_generic as cg
import cubature_search as cs
import minimal_sym_elim as me
import pyramid_elim as pe
import pyramid_orbits as po
import prism_search as ps
import prism_full_reduce as pr
import moment_ladder as ml


class GenericKernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def require_compiled(self, module, *names):
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
            for name in names:
                dispatcher = getattr(module, name)
                self.assertIsNotNone(dispatcher, name)
                self.assertTrue(dispatcher.nopython_signatures, name)

    def test_generic_basis_jet(self):
        names = ("_cube_products_fast", "_simplex_products_fast", "_simplex_gradients_fast",
                 "_jacobi_stacked_fast", "_simplex_jet_fast")
        for dim, degree in ((2, 9), (3, 7)):
            for cls in (cg.CubeBasis, cg.SimplexBasis):
                basis = cls(dim, degree)
                points = (self.rng.uniform(-1, 1, (68, dim)) if cls is cg.CubeBasis else
                          self.rng.dirichlet(np.ones(dim + 1), 68)[:, 1:])
                directions = self.rng.uniform(-1, 1, points.shape)
                v = basis.evaluate_values(points)
                pair = basis.evaluate_values_and_gradients(points)
                jet = basis.evaluate_second_order_jet(points, directions)
                with patch.multiple(cg, **dict.fromkeys(names)):
                    np.testing.assert_array_equal(v, basis.evaluate_values(points))
                    for a, b in zip(pair, basis.evaluate_values_and_gradients(points)):
                        np.testing.assert_array_equal(a, b)
                    for a, b in zip(jet, basis.evaluate_second_order_jet(points, directions)):
                        np.testing.assert_array_equal(a, b)
        self.require_compiled(cg, *names)

    def test_generic_geometry(self):
        points = self.rng.dirichlet(np.ones(4), 36)
        h = cg.generate_halton_points(128, 3, 7)
        relaxed = cg._riesz_relax_on_positive_sphere(points, .02, num_steps=2)
        group = cg.build_symmetry_group("cube", 3, "full")
        images = cg._group_images(np.array([.2, .3, .4]), group)
        distinct = cg._distinct_images(images, 1e-8)
        weights = np.full(len(images), 1 / len(images))
        orbits = me.cluster_weighted_orbits(images, weights, group)
        self.assertEqual(len(orbits), 1)
        self.assertEqual(orbits[0].size, len(images))
        nodes = np.r_[images, images[:4]]
        mass = np.r_[weights, weights[:4]]
        merged = me.deduplicate_weighted_nodes(nodes, mass)
        with patch.multiple(cg, _halton_fast=None, _riesz_force_fast=None, _distinct_images_fast=None):
            np.testing.assert_array_equal(h, cg.generate_halton_points(128, 3, 7))
            np.testing.assert_allclose(relaxed, cg._riesz_relax_on_positive_sphere(points, .02, num_steps=2),
                                       atol=1e-13)
            np.testing.assert_array_equal(distinct, cg._distinct_images(images, 1e-8))
        with patch.multiple(me, _merge_nearby_fast=None, _match_images_fast=None):
            for a, b in zip(merged, me.deduplicate_weighted_nodes(nodes, mass)):
                np.testing.assert_allclose(a, b, atol=1e-14)
            reference = me.cluster_weighted_orbits(images, weights, group)
            self.assertEqual(reference[0].size, orbits[0].size)
        self.require_compiled(cg, "_halton_fast", "_riesz_force_fast", "_distinct_images_fast")
        self.require_compiled(me, "_merge_nearby_fast", "_match_images_fast")

    def test_invariant_cube_products(self):
        for dim, group in ((2, "Bd"), (3, "Oh")):
            basis = cs.Problem(12, group, d=dim)
            points = self.rng.uniform(-1, 1, (128, dim))
            actual = basis.eval_basis(points)
            value_only, none = basis.eval_basis(points, deriv=False)
            self.assertIsNone(none)
            np.testing.assert_array_equal(value_only, actual[0])
            with patch.object(cs, "_invariant_products_fast", None):
                for a, b in zip(actual, basis.eval_basis(points)):
                    np.testing.assert_array_equal(a, b)
        self.require_compiled(cs, "_invariant_products_fast")

    def test_facet_weight_complex_step_backend(self):
        # The real EQW/TW facet solver calls the shared product basis on
        # complex perturbations when assembling its analytical Jacobian.
        from facet_weight_search import evaluate
        for domain in ("triangle", "prism", "pyramid", "tetra"):
            basis = atlas.Basis(domain, 8, check_ortho=False)
            angles = self.rng.uniform(.25, 2.8, (48, atlas.DIM[domain]))
            angles = angles.astype(complex)
            angles[:, 0] += 1e-25j
            for equal in (True, False):
                actual = evaluate(basis, angles, equal)
                with patch.multiple(atlas, _NUMBA_PRODUCT=None, _NUMBA_TETRA=None):
                    reference = evaluate(basis, angles, equal)
                for a, b in zip(actual, reference):
                    np.testing.assert_allclose(a.real, b.real, rtol=2e-13, atol=1e-13)
                    np.testing.assert_allclose(a.imag / 1e-25, b.imag / 1e-25,
                                               rtol=2e-12, atol=1e-12)
        self.require_compiled(atlas, "_NUMBA_PRODUCT", "_NUMBA_TETRA")

    def test_complex_step_products(self):
        for domain in ("triangle", "prism", "pyramid", "tetra", "cube"):
            d = atlas.DIM[domain]
            points = self.rng.dirichlet(np.ones(d+1), 80)[:, :d]
            points[0] = 0
            points[0, -1] = 1
            for complex_step in (False, True):
                X = points.astype(complex) + 1e-30j if complex_step else points
                actual = atlas.raw(domain, 12, X)
                with patch.multiple(atlas, _NUMBA_PRODUCT=None, _NUMBA_TETRA=None, _box_products_fast=None):
                    expected = atlas.raw(domain, 12, X)
                np.testing.assert_allclose(actual.real, expected.real, atol=1e-13, rtol=1e-13)
                if complex_step:
                    np.testing.assert_allclose(actual.imag / 1e-30, expected.imag / 1e-30,
                                               atol=2e-11, rtol=1e-13)
        self.require_compiled(atlas, "_NUMBA_PRODUCT", "_NUMBA_TETRA", "_box_products_fast")

    def test_pyramid_basis(self):
        points = np.c_[self.rng.uniform(-1, 1, (100, 2)), self.rng.uniform(0, 1, 100)]
        for group in ("C2", "C4", "C4v"):
            basis = pe.Basis(14, group)
            v, g = basis(points)
            np.testing.assert_allclose(v, basis(points, grad=False), atol=1e-13)
            with patch.multiple(pe, _vertical_fast=None, _basis_products_fast=None):
                vv, gg = basis(points)
            np.testing.assert_allclose(v, vv, atol=1e-12)
            np.testing.assert_allclose(g, gg, atol=1e-11)
        self.require_compiled(pe, "_vertical_fast", "_basis_products_fast")

    def test_pyramid_orbit_derivatives(self):
        n = 9
        c, a, d, g = 2, 3, 4, 2
        N = c+a+d+g
        index = np.array([(2*i, 2*j, k) for i in range(n//2+1) for j in range(i+1)
                          for k in range(n-2*i-2*j+1)])
        w, z, x, y = self.rng.random((4, N))
        x[:c] = y[:c+a] = 0
        y[c+a:c+a+d] = x[c+a:c+a+d]
        args = (n, *index.T, w, z, x, y, c, a, d, g)
        actual = po.raw_moment_jacobian(*args)
        with patch.object(po, "_moment_jacobian_fast", None):
            expected = po.raw_moment_jacobian(*args)
        for A, B in zip(actual, expected):
            np.testing.assert_allclose(A, B, atol=1e-14)
        self.require_compiled(po, "_moment_jacobian_fast")

    def test_prism_chain_and_invariants(self):
        P, S = 9, 3
        N = 2*P+S
        J = self.rng.normal(size=(80, 4*N))
        Q = self.rng.random((N, 3))
        pairs = self.rng.random((P, 3))
        singles = self.rng.random((S, 3))
        a = ps.collapse_jacobian(J.copy(), Q)
        b = ps.mirror_jacobian(J, pairs, singles)
        with patch.multiple(ps, _duffy_jacobian_fast=None, _mirror_jacobian_fast=None):
            np.testing.assert_allclose(a, ps.collapse_jacobian(J.copy(), Q), atol=1e-13)
            np.testing.assert_allclose(b, ps.mirror_jacobian(J, pairs, singles), atol=1e-13)
        rows = np.c_[self.rng.dirichlet(np.ones(3), 50), self.rng.random((50, 2))]
        powers = np.array([(i, j, k) for i in range(8) for j in range(6) for k in range(8)
                           if 2*i+3*j+2*k <= 15])
        moments = pr.invariant_moments(rows, powers)
        jac = pr.invariant_jacobian(rows, powers)
        with patch.object(pr, "_prism_invariants_fast", None):
            np.testing.assert_allclose(moments, pr.invariant_moments(rows, powers), atol=1e-12)
            np.testing.assert_allclose(jac, pr.invariant_jacobian(rows, powers), atol=1e-12)
        self.require_compiled(ps, "_duffy_jacobian_fast", "_mirror_jacobian_fast")
        self.require_compiled(pr, "_prism_invariants_fast")

    def test_ladder_grid(self):
        actual = np.asarray(list(ml.triangle_grid(8, 7, 0)))
        with patch.object(ml, "_triangle_grid_fast", None):
            expected = np.asarray(list(ml.triangle_grid(8, 7, 0)))
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        self.require_compiled(ml, "_triangle_grid_fast")


if __name__ == "__main__":
    unittest.main()
