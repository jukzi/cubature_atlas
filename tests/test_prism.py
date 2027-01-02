"""Triangular prism (triangle x [-1,1]): geometry, symmetry, integration and certification."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import atlas_symmetry
import build_atlas
import cubature_atlas
import verify_rigorous


def product_rule(m):
    """Collapsed Gauss rule on the triangle times Gauss-Legendre in z, m nodes per direction."""
    x, w = np.polynomial.legendre.leggauss(m)
    u, wu = (x + 1) / 2, w / 2
    rows = []
    for a, b, c in product(range(m), repeat=3):
        rows.append([u[a] * (1 - u[b]), u[b], x[c], wu[a] * wu[b] * (1 - u[b]) * w[c]])
    rows = np.array(rows)
    return rows[:, :3], rows[:, 3]


class PrismTests(unittest.TestCase):
    def test_domain(self):
        for p in [(0, 0, -1), (1, 0, 1), (.5, .5, 0)]:
            self.assertAlmostEqual(build_atlas.margin("prism", np.array([p])), 0.0)
        for p in [(0.6, 0.6, 0), (0.1, 0.1, 1.01), (-0.01, 0.2, 0)]:
            self.assertLess(build_atlas.margin("prism", np.array([p])), 0)
        self.assertEqual(len(atlas_symmetry.domain_maps("prism")), 12)
        self.assertEqual(atlas_symmetry.prism_schoenflies(atlas_symmetry.domain_maps("prism")), "D3h")

    def test_product_rule(self):
        X, W = product_rule(3)
        self.assertAlmostEqual(W.sum(), 1.0)
        self.assertLess(build_atlas.moment_residual("prism", 4, X, W), 1e-14)
        self.assertGreater(build_atlas.moment_residual("prism", 5, X, W), 1e-6)
        r = {"domain": "prism", "nodes": X.tolist(), "weights": W.tolist()}
        self.assertEqual(atlas_symmetry.rule_symmetry_key(r), "c2v")

    def test_solver_basis_is_orthonormal(self):
        B = cubature_atlas.Basis("prism", 5)
        self.assertLess(B.ortho, 1e-12)

    def test_certification(self):
        X, W = product_rule(3)
        Xq = [list(map(Fraction, p)) for p in X]
        Wq = list(map(Fraction, W))
        st = verify_rigorous.stored_check("prism", 4, Xq, Wq)
        self.assertTrue(st["res_ok"])
        self.assertEqual(st["quality_exact"], "PI")
        res = verify_rigorous.prove("prism", 4, X.tolist(), W.tolist(), Xq, 0.0)
        self.assertTrue(res["proved"])

    def test_certified_float_product_and_exact_fallback(self):
        try:
            import flint  # noqa: F401
        except ImportError:
            self.skipTest("python-flint is not installed")
        import prism_proof
        import prism_equal_sym_proof
        from unittest.mock import patch
        X, W = product_rule(5)
        Xq = [list(map(Fraction, p)) for p in X]
        Wq = list(map(Fraction, W))
        with patch.object(prism_proof, "krawczyk_row_sums", side_effect=AssertionError("unexpected fallback")):
            stored, fast = prism_proof.check(8, Xq, Wq)
        with patch.object(prism_equal_sym_proof, "float_row_sums", return_value=np.full(165, np.inf)):
            with patch.object(prism_proof, "krawczyk_row_sums", wraps=prism_proof.krawczyk_row_sums) as fallback:
                _, exact = prism_proof.check(8, Xq, Wq, stored=stored)
                self.assertTrue(fallback.called)
        self.assertTrue(fast["proved"] and exact["proved"])
        self.assertEqual(fast["dist"], exact["dist"])

    def test_orthogonal_basis_proof_at_a_high_degree(self):
        """The Legendre product proof fails from degree 13 on (ill-conditioned); the orthogonal basis of tools/prism_proof.py proves it."""
        try:
            import flint  # noqa: F401
        except ImportError:
            self.skipTest("python-flint is not installed")
        import prism_proof
        X, W = product_rule(8)  # exact to degree 14
        Xq = [list(map(Fraction, p)) for p in X]
        Wq = list(map(Fraction, W))
        ex = prism_proof.check(13, Xq, Wq)[1]
        self.assertTrue(ex["proved"], ex)
        self.assertTrue(ex["pos"])
        self.assertLess(ex["dist"], 1e-10)


if __name__ == "__main__":
    unittest.main()
