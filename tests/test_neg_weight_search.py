"""Unit tests for code/neg_weight_search.py."""

import json
import contextlib
import io
import numpy as np
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import build_atlas
import gap_search
import neg_weight_search as nws
import verify_rigorous as vr
from rule_io import load_rule


class SignedKernelTests(unittest.TestCase):
    def test_compiled_gap_tables_match_numpy(self):
        from unittest.mock import patch

        rng = np.random.default_rng(42)
        for dom, dim in (("triangle", 2), ("tetra", 3)):
            exponents, _ = build_atlas.monomials(dom, 9)
            points = rng.uniform(-0.2, 1.2, (33, dim+1))[:, :dim]
            points[:dim+1] = np.vstack((np.zeros(dim), np.eye(dim)))
            weights = rng.uniform(-1, 1, len(points))
            for jac in (False, True):
                values, derivatives = gap_search._moment_arrays(points, exponents, weights, 9, dim+1, jac)
                with patch.multiple(gap_search, compiled_moments=None, compiled_powers=None):
                    ref, ref_derivatives = gap_search._moment_arrays(points, exponents, weights, 9, dim+1, jac)
                np.testing.assert_allclose(values, ref, rtol=2e-15, atol=1e-15)
                np.testing.assert_allclose(derivatives[:, :, :dim], ref_derivatives[:, :, :dim],
                                           rtol=2e-15, atol=1e-15)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
            self.assertIsNotNone(gap_search.compiled_moments)
            self.assertIsNotNone(gap_search.compiled_powers)
        if gap_search.compiled_moments is not None:
            self.assertTrue(gap_search.compiled_moments.nopython_signatures)
            self.assertTrue(gap_search.compiled_powers.nopython_signatures)

    def test_packed_boundary_system_matches_reference(self):
        rng = np.random.default_rng(15)
        for dom in ("square", "cube", "triangle", "tetra"):
            group, _ = nws.build_basis_and_group(dom, 3, "full")
            catalog = nws.orbit_catalog(dom, "full", group)
            counts = tuple(1 if dof == 0 else 4 for _, _, _, dof in catalog)
            orbits = nws.build_initial_orbits(dom, catalog, counts, rng)
            layout = nws.cg.orbit_layout(orbits)
            reps = rng.uniform(-1.3, 1.3, layout.origins.shape)
            reps[0] = 0
            reps[1] = 0
            reps[1, 0] = 1
            for margin in (0., -0.8):
                ref_viol, ref_grad = nws.boundary_violation_and_grad(dom, reps, margin)
                for include_weights in (False, True):
                    ref_jac = nws.boundary_penalty_jacobian(orbits, ref_grad, include_weights)
                    packed = nws._packed_boundary_layout(layout, include_weights)
                    viol, jac = nws._boundary_system(dom, reps, margin, orbits, include_weights, packed)
                    np.testing.assert_allclose(viol, ref_viol, atol=1e-15, rtol=1e-15)
                    np.testing.assert_allclose(jac, ref_jac, atol=1e-15, rtol=1e-15)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
            self.assertIsNotNone(nws._boundary_fast)
        if nws._boundary_fast is not None:
            self.assertTrue(nws._boundary_fast.nopython_signatures)

    def test_pair_distance_kernel_matches_tensor_reference(self):
        from unittest.mock import patch

        rng = np.random.default_rng(42)
        points = rng.normal(size=(121, 6))[:, ::2]
        for duplicate in (False, True):
            if duplicate:
                points[-1] = points[0]
            actual = nws.min_pairwise_distance(points)
            with patch.object(nws, "_distance_fast", None):
                expected = nws.min_pairwise_distance(points)
            self.assertAlmostEqual(actual, expected, places=14)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
            self.assertIsNotNone(nws._distance_fast)
        if nws._distance_fast is not None:
            self.assertTrue(nws._distance_fast.nopython_signatures)


class NegWeightSearchTests(unittest.TestCase):
    def test_expired_deadline_avoids_expensive_basis_construction(self):
        from unittest.mock import patch
        with patch.object(nws,"build_basis_and_group") as build:
            self.assertEqual(nws.search_rules("cube",13,125,deadline=0),[])
        build.assert_not_called()
        with patch.object(build_atlas,"monomials") as moments:
            self.assertIsNone(gap_search.search("cube",13,"MPC",[125],42,4,None,
                                                quality="NI",deadline=0))
        moments.assert_not_called()

    def test_auto_shares_time_across_symmetry_groups(self):
        from unittest.mock import patch
        current = [100.]
        visited = []
        def fit(**kwargs):
            visited.append((kwargs["symmetry"], kwargs["deadline"]-current[0]))
            current[0] = kwargs["deadline"]
            return []
        with tempfile.TemporaryDirectory() as output, \
                patch.object(nws.time,"monotonic",side_effect=lambda:current[0]), \
                patch.object(nws,"search_rules",side_effect=fit):
            nws.main(["--domain","cube","--degree","13","--points","125",
                      "--symmetry","auto","--time-limit","12","--out",output])
        self.assertEqual([x[0] for x in visited],list(nws.DEFAULT_SYMMETRIES["cube"]))
        np.testing.assert_allclose([x[1] for x in visited],2.)
        self.assertEqual(current[0],112.)

    def test_varpro_zero_singular_value_is_masked(self):
        # Two coincident unrestricted square orbits at the origin: for degree
        # one, the VarPro matrix has rows [1, 1], [0, 0], [0, 0]. Its second
        # singular value is exactly zero, not just small.
        group, basis = nws.build_basis_and_group("square", 1, "none")
        catalog = nws.orbit_catalog("square", "none", group)
        orbits = nws.build_initial_orbits("square", catalog, (2,), np.random.default_rng(42))
        theta0 = np.zeros(4)
        with np.errstate(divide="raise", invalid="raise"):
            theta, weights = nws.solve_varpro_stage(
                "square", basis, orbits, theta0, 0.0, 0.0, max_iter=0
            )
        np.testing.assert_array_equal(theta, theta0)
        np.testing.assert_allclose(weights, [0.5, 0.5], atol=1e-14)

    def test_failed_gram_factorization_does_not_abort_signed_fit(self):
        from unittest.mock import patch

        # A genuine central NO rule of degree 3 on the square, with one
        # exterior pair and a negative centroid. Perturb its centroid
        # weight so the solver must actually factor a damped Gram matrix.
        nodes = np.array([[0., 0.], [.5, 0.], [-.5, 0.], [0., 1.5], [0., -1.5]])
        weights = np.array([-52/27 + .01, 8/3, 8/3, 8/27, 8/27])
        original = gap_search.cho_factor
        calls = 0

        def fail_first(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise np.linalg.LinAlgError("simulated loss of positive definiteness")
            return original(*args, **kwargs)

        with patch.object(gap_search, "cho_factor", side_effect=fail_first):
            with contextlib.redirect_stdout(io.StringIO()):
                result = gap_search.search("square", 3, "MPC", [5], 0, 1, None,
                                           starts=[(nodes, weights)], quality="NO")
        self.assertGreater(calls, 1)
        self.assertIsNotNone(result)
        X, w = result
        self.assertLess(build_atlas.moment_residual("square", 3, X, w), 3e-14)
        self.assertEqual(build_atlas.quality(w.min(), build_atlas.margin("square", X)), "NO")

    def test_outside_square_start_rank_loss_is_budgeted(self):
        # This seeded N=4 attempt previously raised LinAlgError and stopped
        # the family driver's whole count ladder before it tried N=5.
        with contextlib.redirect_stdout(io.StringIO()):
            result = gap_search.search("square", 3, "MPC", [4], 4, 15, None, quality="NO")
        if result is not None:
            X, w = result
            self.assertLess(build_atlas.moment_residual("square", 3, X, w), 3e-14)
            self.assertEqual(build_atlas.quality(w.min(), build_atlas.margin("square", X)), "NO")

    def test_exact_ni_fit_is_not_a_no_rule(self):
        # Classical degree-three five-point tetrahedron: negative centroid
        # weight but every node is inside, so it must not enter the NO family.
        nodes = np.full((5, 3), 1 / 6)
        nodes[0] = 1 / 4
        nodes[2:, :] += np.eye(3) / 3
        weights = np.array([-2 / 15] + [3 / 40] * 4)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = gap_search.search(
                "tetra", 3, "MPC", [5], 5, 1, None,
                starts=[(nodes, weights)], quality="NO"
            )
        self.assertIsNone(result)
        self.assertIn("rejected exact distinct fits by quality (NI: 1); requested NO", output.getvalue())

    def test_modest_high_degree_deficit_admits_special_central_layout(self):
        # Cube degree 17 central invariants: 525 equations; 131 paired
        # generic representatives carry 524 unknowns. Counting is a search
        # priority, not a proof of nonexistence.
        catalog = [(1,None,None,0),(2,None,None,3)]
        self.assertEqual(nws.enumerate_orbit_structures(catalog,262,525),[])
        self.assertEqual(nws.candidate_orbit_structures(catalog,262,525,17),[(0,131)])

    def test_rank_inadmissible_negative_orbit_is_not_randomized(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        # Degree-three triangle rank is 3; N=4 permits at most one negative
        # node, incompatible with a single four-point orbit.
        catalog=[(4,None,None,2)]
        with patch.object(nws,"build_basis_and_group",return_value=([],SimpleNamespace(num_basis=10))), \
                patch.object(nws,"orbit_catalog",return_value=catalog), \
                patch.object(nws,"build_initial_orbits") as initialize:
            found=nws.search_rules("triangle",3,4,quality="NI",symmetry="full",verbose=False)
        self.assertEqual(found,[])
        initialize.assert_not_called()

    def test_orbit_catalogs_cover_all_domains_and_symmetries(self):
        for dom, syms in nws.DEFAULT_SYMMETRIES.items():
            for sym in syms:
                group, sym_basis = nws.build_basis_and_group(dom, 3, sym)
                catalog = nws.orbit_catalog(dom, sym, group)
                self.assertGreaterEqual(len(catalog), 1)
                self.assertGreater(sym_basis.num_basis, 0)

    def test_tetra_deg3_five_point_ni_search_and_deterministic_replay(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            rc1 = nws.main([
                "--domain", "tetra",
                "--degree", "3",
                "--points", "5",
                "--quality", "NI",
                "--symmetry", "full",
                "--seed", "0",
                "--starts", "5",
                "--out", tmp1,
                "--quiet",
            ])
            self.assertEqual(rc1, 0)
            out_path = Path(tmp1) / "CA-T3-03-5-NI-MPCNI.json"
            self.assertTrue(out_path.exists())
            rule = load_rule(out_path)
            self.assertEqual(rule["quality"], "NI")
            self.assertEqual(rule["symmetry"], "full")
            self.assertEqual(rule["family"], "minimal_pointcount_for_degree_n_NI")
            self.assertIn("reproduce", rule)
            self.assertEqual(rule["reproduce"]["script"], "code/neg_weight_search.py")
            self.assertEqual(rule["reproduce"]["seed"], 0)
            self.assertLess(min(rule["weights"]), -0.1)

            # Rigorous interval proof must succeed with quality_proved == "NI".
            proof = vr.check_rule(str(out_path))
            ok1, ok2 = vr.verdict(proof)
            self.assertTrue(ok1)
            self.assertTrue(ok2)
            self.assertEqual(proof["exist"]["quality_proved"], "NI")

            # Single-start replay produces bitwise-identical nodes and weights.
            rc2 = nws.main([
                "--domain", "tetra",
                "--degree", "3",
                "--points", "5",
                "--quality", "NI",
                "--symmetry", "full",
                "--seed", "0",
                "--starts", "5",
                "--structure-index", "0",
                "--start-index", "0",
                "--out", tmp2,
                "--quiet",
            ])
            self.assertEqual(rc2, 0)
            rule2 = load_rule(Path(tmp2) / "CA-T3-03-5-NI-MPCNI.json")
            self.assertEqual(rule["nodes"], rule2["nodes"])
            self.assertEqual(rule["weights"], rule2["weights"])

    def test_no_rule_search_and_rigorous_proof(self):
        # Square degree 3 with 5 points (central symmetry: origin + two antipodal pairs)
        # has 4 even-degree moment equations and 7 unknowns, readily yielding a well-conditioned
        # NO rule with a negative weight and an exterior pair.
        with tempfile.TemporaryDirectory() as tmp:
            rc = nws.main([
                "--domain", "square",
                "--degree", "3",
                "--points", "5",
                "--quality", "NO",
                "--symmetry", "central",
                "--seed", "0",
                "--starts", "15",
                "--bound", "0.8",
                "--out", tmp,
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            out_path = Path(tmp) / "CA-C2-03-5-NO-MPCNO.json"
            self.assertTrue(out_path.exists())
            rule = load_rule(out_path)
            self.assertEqual(rule["quality"], "NO")
            self.assertEqual(rule["family"], "minimal_pointcount_for_degree_n_NO")
            self.assertLess(min(rule["weights"]), 0.0)
            self.assertLess(build_atlas.margin("square", rule["nodes"]), -1e-3)
            proof = vr.check_rule(str(out_path))
            ok1, ok2 = vr.verdict(proof)
            self.assertTrue(ok1)
            self.assertTrue(ok2)
            self.assertEqual(proof["exist"]["quality_proved"], "NO")


if __name__ == "__main__":
    unittest.main()
