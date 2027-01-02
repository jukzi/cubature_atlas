"""Exact simplex norms and invariant completeness without a dense grid."""
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import roots_jacobi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from four_d_basis import (simplex_dubiner_scale, invariant_dimension,
                          invariant_basis, fixed_workspace_bytes)
import tw4d_lm as tw
from equal_lm_4d import Model


class FourDBasisTests(unittest.TestCase):
    def test_exact_norm_matches_old_conical_grid(self):
        q = 3
        e = tw.exponents(q)
        rules = [roots_jacobi(q + 1, 3-k, 0) for k in range(4)]
        grid = np.array(list(itertools.product(*[(r[0] + 1)/2 for r in rules])))
        w = np.prod(np.array(list(itertools.product(*[r[1]/r[1].sum() for r in rules]))), axis=1)
        x = np.empty_like(grid)
        left = np.ones(len(grid))
        for k in range(4):
            x[:, k] = left*grid[:, k]
            left *= 1-grid[:, k]
        v = tw.dubiner(x, e, q, False)[0]
        scale = simplex_dubiner_scale(e)
        np.testing.assert_allclose(scale, 1/np.sqrt(w @ (v*v)), rtol=2e-13)
        o = v*scale
        np.testing.assert_allclose(o.T @ (w[:, None]*o), np.eye(len(e)), atol=3e-13)

    def test_analytic_norm_high_degree_no_grid(self):
        e = tw.exponents(20)
        scale = simplex_dubiner_scale(e)
        self.assertEqual(len(scale), 10626)
        self.assertEqual(scale[0], 1)
        self.assertTrue(np.all(np.isfinite(scale)) and np.min(scale) > 0)

    def test_high_degree_workspace_tracks_the_invariant_rank(self):
        for degree, representatives in ((17, 300), (20, 532)):
            e = tw.exponents(degree)
            g = tw.group_elements(True, tw.SIMPLEX_GROUPS["c5"])
            memory = fixed_workspace_bytes(e, g, True, representatives)
            # Old normalization allocated a full Gauss grid of (q+1)^4 rows.
            old_grid = 8 * (degree+1)**4 * len(e)
            self.assertLess(memory, old_grid)
            self.assertGreater(memory, 8*len(e)*representatives)

    def test_complete_invariants_and_legacy_span(self):
        for dom, group, simplex in (("pentatope", "c5", True),
                                     ("tesseract", "s4", False)):
            with self.subTest(dom=dom):
                p = tw.Problem(dom, 4, group)
                expected = invariant_dimension(p.E, p.G, simplex)-1
                self.assertEqual(p.m, expected)
                np.testing.assert_allclose(p.U.T@p.U, np.eye(expected), atol=1e-12)
                rng = np.random.default_rng(42)
                y = (rng.dirichlet(np.ones(5), 2*len(p.E))[:, 1:] if simplex
                     else rng.uniform(-1, 1, (2*len(p.E), 4)))
                averaged = sum(p.basis_values(y@a.T+b)[:, 1:] for a,b in p.G)/len(p.G)
                _, s, vt = np.linalg.svd(averaged, full_matrices=False)
                old = vt[s > s[0]*1e-9].T
                self.assertEqual(old.shape[1], expected)
                np.testing.assert_allclose(p.U@p.U.T, old@old.T, atol=1e-10)
                for a,b in p.G:
                    np.testing.assert_allclose(p.project(p.basis_values(y@a.T+b)),
                                               p.project(p.basis_values(y)), atol=1e-10)

    def test_equal_model_uses_same_nonconstant_subspace(self):
        model = Model("pentatope", 4, "c5")
        expected = invariant_dimension(model.exps, model.group, True)-1
        self.assertEqual(model.basis.shape[1], expected)
        np.testing.assert_allclose(model.basis.T @ model.basis, np.eye(expected), atol=1e-12)
        np.testing.assert_allclose(model.full, model.ortho@model.basis, atol=1e-15)
        y = np.random.default_rng(2).dirichlet(np.ones(5), 5)[:, 1:]
        for a,b in model.group:
            np.testing.assert_allclose(model.raw(y)[0]@model.full,
                                       model.raw(y@a.T+b)[0]@model.full, atol=1e-10)

    def test_workspace_checked_before_evaluation(self):
        e = tw.exponents(10)
        g = tw.group_elements(True, tw.SIMPLEX_GROUPS["c5"])
        with patch("four_d_basis.workspace_budget_bytes", return_value=100),              patch("four_d_basis.svd", side_effect=AssertionError("allocated SVD")):
            with self.assertRaises(MemoryError):
                invariant_basis(e, g, True, lambda _: self.fail("evaluated basis"),
                                np.random.default_rng(3))


if __name__ == "__main__":
    unittest.main()
