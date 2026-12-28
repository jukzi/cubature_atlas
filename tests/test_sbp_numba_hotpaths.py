"""Compiled production paths for collocated moments, Jacobians and chunked fits."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import atlas_kernels
import sbp_collocated as sbp
from sbp_collocated_large import Large


DISPATCHERS = ("_triangle_fast", "_map_orbits_fast", "_assemble_fast", "_box_fast", "_tetra_fast", "_jacobi_fast")


def require_compiled(test, names):
    if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
        for name in names:
            dispatcher = getattr(sbp, name)
            test.assertIsNotNone(dispatcher, msg=name)
            test.assertTrue(dispatcher.nopython_signatures, msg=name)


class SbpNumbaHotpathTests(unittest.TestCase):
    def test_triangle_layouts_and_values_only(self):
        rng = np.random.default_rng(42)
        bary = np.vstack([np.eye(3), rng.dirichlet(np.ones(3), size=20)])
        for major in (False, True):
            for values_only in (False, True):
                values, grads = sbp._pkd_raw_fast_2d(14, bary, degree_major=major, values_only=values_only)
                require_compiled(self, ("_triangle_fast", "_jacobi_fast"))
                with patch.multiple(sbp, _triangle_fast=None, _jacobi_fast=None):
                    ref, ref_grad = sbp._pkd_raw_fast_2d(14, bary, degree_major=major, values_only=values_only)
                np.testing.assert_allclose(values, ref, rtol=2e-13, atol=2e-13)
                if values_only:
                    self.assertIsNone(grads)
                else:
                    np.testing.assert_allclose(grads, ref_grad, rtol=3e-13, atol=3e-12)

    def test_orbit_maps_and_moment_jacobians(self):
        rng = np.random.default_rng(43)
        cases = [("triangle", 13, sbp.build_triangle_boundary_orbits(13, "sbp-lgl"),
                  ["center", "sym3", "gen6"] * 8),
                 ("tetra", 11, sbp.build_tetra_boundary_orbits_from_face(np.array([[.5, .5, 0.]])),
                  ["center", "sym4", "sym6", "sym12", "gen24"] * 4),
                 ("square", 15, sbp.build_square_boundary_orbits(15, "lgl"),
                  ["center", "axis", "diag", "gen"] * 8),
                 ("cube", 15, sbp.build_cube_boundary_orbits(15, "lgl"),
                  ["center", "axis", "diag2", "diag3", "plane0", "plane2", "gen"] * 4)]
        for dom, degree, fixed, kinds in cases:
            with self.subTest(dom=dom):
                prob = sbp.CollocatedProblem(dom, degree, fixed, kinds)
                theta = rng.normal(0.0, .8, size=prob.n_params)
                weights, reps, jacs = prob.unpack(theta)
                require_compiled(self, ("_map_orbits_fast",))
                for i, (kind, sl) in enumerate(zip(kinds, prob.coord_slices)):
                    mapping = sbp._box_orbit_rep_and_jac if prob.is_box else sbp._simplex_orbit_rep_and_jac
                    expected, _, expected_jac = mapping(prob.dim, kind, theta[sl])
                    np.testing.assert_allclose(reps[i], expected, rtol=4e-15, atol=4e-15)
                    np.testing.assert_allclose(jacs[i], expected_jac, rtol=4e-15, atol=4e-15)
                r, j = prob.residual_and_jacobian(theta)
                residual = prob.residual_only(theta)
                require_compiled(self, ("_assemble_fast",))
                if dom in ("square", "cube"):
                    require_compiled(self, ("_box_fast",))
                elif dom == "tetra":
                    require_compiled(self, ("_tetra_fast", "_jacobi_fast"))
                with patch.multiple(sbp, **dict.fromkeys(DISPATCHERS)), patch.object(atlas_kernels, "_fill_fast", None):
                    ref, ref_j = prob.residual_and_jacobian(theta)
                    ref_residual = prob.residual_only(theta)
                np.testing.assert_allclose(r, ref, rtol=3e-12, atol=3e-12)
                np.testing.assert_allclose(j, ref_j, rtol=3e-12, atol=3e-12)
                np.testing.assert_allclose(residual, ref_residual, rtol=3e-12, atol=3e-12)
                np.testing.assert_allclose(residual, r, rtol=3e-12, atol=3e-12)
                # Independently check a coordinate column by finite differences.
                i = prob.n_params - 1
                step = np.zeros_like(theta)
                step[i] = 1e-6
                fd = (prob.residual_only(theta + step) - prob.residual_only(theta - step)) / (2e-6)
                np.testing.assert_allclose(j[:, i], fd, rtol=3e-5, atol=3e-6)

    def test_variable_projection_value_and_derivative_paths_agree(self):
        prob = sbp.CollocatedProblem("triangle", 13, sbp.build_triangle_boundary_orbits(13, "sbp-lgl"),
                                     ["center", "sym3", "gen6", "gen6", "gen6", "gen6"])
        theta = np.random.default_rng(45).normal(size=prob.n_params)
        projected = sbp._vp_fit(prob, theta, jac=True)
        value_only = sbp._vp_fit(prob, theta, jac=False)
        require_compiled(self, ("_triangle_fast", "_map_orbits_fast"))
        with patch.multiple(sbp, **dict.fromkeys(DISPATCHERS)):
            reference = sbp._vp_fit(prob, theta, jac=True)
        for actual, expected in zip(projected, reference):
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)
        for actual, expected in zip(value_only, projected):
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)

    def test_large_chunk_matches_full_moment_columns(self):
        prob = sbp.CollocatedProblem("triangle", 15, sbp.build_triangle_boundary_orbits(15, "sbp-lgl"),
                                     ["center", "sym3", "gen6"] * 12)
        theta = np.random.default_rng(44).normal(size=prob.n_params)
        large = Large.__new__(Large)
        large.prob = prob
        large.m = prob.m
        large.weights_only = False
        a, b = 4, 25
        residual, jac = large._free_chunk(theta, a, b, True)
        require_compiled(self, ("_triangle_fast", "_map_orbits_fast", "_assemble_fast"))
        r_only, no_jac = large._free_chunk(theta, a, b, False)
        self.assertIsNone(no_jac)
        _, full = prob.residual_and_jacobian(theta)
        cols = large._columns(a, b)
        np.testing.assert_allclose(jac, full[:, cols], rtol=3e-12, atol=3e-12)
        np.testing.assert_allclose(residual, r_only, rtol=3e-12, atol=3e-12)
        with patch.multiple(sbp, **dict.fromkeys(DISPATCHERS)):
            ref, ref_j = large._free_chunk(theta, a, b, True)
        np.testing.assert_allclose(residual, ref, rtol=3e-12, atol=3e-12)
        np.testing.assert_allclose(jac, ref_j, rtol=3e-12, atol=3e-12)


if __name__ == "__main__":
    unittest.main()
