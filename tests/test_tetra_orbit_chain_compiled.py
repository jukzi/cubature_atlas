"""Parity of the shared compiled simplex basis in the tetrahedral orbit solver."""
from pathlib import Path
import json
import os
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from cubature_generic import _simplex_products_fast, _simplex_gradients_fast
from rule_io import unpack_rule
import sym_elim as se
import tetra_orbit_chain as tc
from tetra_orbit_chain_compiled import CompiledTetraBasis


class CompiledTetraOrbitBasisTests(unittest.TestCase):
    def test_raw_values_and_gradients(self):
        points = np.random.default_rng(42).dirichlet(np.ones(4), 35)[:, 1:]
        points[:4] = np.eye(4)[:, 1:]
        for degree in (0, 7, 25):
            reference = tc.AnalyticTetraBasis(degree)
            adapted = CompiledTetraBasis(degree)
            expect, expect_grad = reference.raw_basis(points)
            actual, actual_grad = adapted.raw_basis(points)
            np.testing.assert_allclose(actual, expect, atol=2e-12, rtol=2e-12)
            np.testing.assert_allclose(adapted.raw_values(points), expect,
                                       atol=2e-12, rtol=2e-12)
            for x, y in zip(actual_grad, expect_grad):
                np.testing.assert_allclose(x, y, atol=2e-9, rtol=2e-12)
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA") == "1":
            for dispatcher in [_simplex_products_fast, _simplex_gradients_fast]:
                self.assertTrue(getattr(dispatcher, "nopython_signatures", ()))

    def test_invariant_residual_and_jacobian(self):
        path = ROOT / "rules/minimal_fully_symmetric/tetra/CA-T3-07-35-PI-MSYM.json"
        rule = unpack_rule(json.loads(path.read_text()))
        group = se.make_group(se.GENS["s4"])
        orbits = se.decompose(group, np.asarray(rule["nodes"]), np.asarray(rule["weights"]))
        legacy = tc.AnalyticTetraBasis(7)
        adapted = CompiledTetraBasis(7)
        blocks, count = tc.build_invariant_blocks(group, legacy, seed=4)
        legacy_problem = tc.FastOrbitProblem(legacy, blocks, count)
        adapted_problem = tc.FastOrbitProblem(adapted, blocks, count)
        x = legacy_problem.setup(orbits)
        np.testing.assert_array_equal(adapted_problem.setup(orbits), x)
        # Compare residuals/Jacobians under one invariant projection so that the
        # test is not sensitive to QR pivot choices inside the projection setup.
        np.testing.assert_allclose(legacy_problem.res(x), adapted_problem.res(x),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(legacy_problem.jac(x), adapted_problem.jac(x),
                                   atol=2e-11, rtol=2e-12)
        self.assertLess(np.linalg.norm(adapted_problem.res(x)), 1e-11)


if __name__ == "__main__":
    unittest.main()
