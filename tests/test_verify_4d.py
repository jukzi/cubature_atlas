"""Interval proof of fully symmetric rules on the tesseract and the pentatope (tools/verify_4d.py)."""

from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d

A3 = Fraction("0.577350269189625764509148780502")        # 1 / sqrt(3)


def tesseract_rule(a):
    nodes = [tuple(s * a for s in signs) for signs in product((1, -1), repeat=4)]
    return nodes, [Fraction(1)] * 16


class Verify4dTests(unittest.TestCase):
    def test_central_basis_all_invariants(self):
        basis = verify_4d.CentralBasis(5)
        self.assertEqual(len(basis.exps), 46)
        self.assertIn((1, 1, 0, 0), basis.exps)
        self.assertEqual(basis.integrals[basis.exps.index((1, 1, 0, 0))], 0)
        self.assertNotIn((1, 0, 0, 0), basis.exps)

    def test_central_rule_degree_three(self):
        # Rotated cross-polytope has covariance I/3 and is exact to degree 3.
        # Rotate coordinates 0,1 by arctan(3/4), breaking full and quarter-turn symmetry.
        a = Fraction("1.154700538379251529")
        # Orthogonal 4D Hadamard matrix first spreads cross-polytope axes
        # through all coordinates; a 3/5,4/5 rotation preserves interiority.
        cols = [(1,1,1,1),(1,-1,1,-1),(1,1,-1,-1),(1,-1,-1,1)]
        nodes = []
        for x,y,z,t in cols:
            v = (a*(3*x-4*y)/10,a*(4*x+3*y)/10,a*z/2,a*t/2)
            v = ((24*v[0]-7*v[2])/25,v[1],(7*v[0]+24*v[2])/25,v[3])
            nodes += [v,tuple(-u for u in v)]
        weights = [Fraction(2)]*8
        self.assertIsNotNone(verify_4d.central_orbits(nodes, weights))
        stored, exist = verify_4d.check("tesseract",3,nodes,weights)
        self.assertTrue(exist["proved"],exist)
        self.assertTrue(stored["res_ok"])
        self.assertEqual(exist["equations"],11)
        weights[0] += Fraction(1,100)
        self.assertIsNone(verify_4d.central_orbits(nodes, weights))

    def test_central_origin_and_missing_pair(self):
        z = (Fraction(0),)*4
        a = (Fraction(1,3),Fraction(1,5),Fraction(2,7),Fraction(1,2))
        nodes = [z,a,tuple(-x for x in a)]
        self.assertEqual(len(verify_4d.central_orbits(nodes,[Fraction(1)]*3)),2)
        self.assertIsNone(verify_4d.central_orbits(nodes[:-1],[Fraction(1)]*2))
        self.assertIsNone(verify_4d.central_orbits([z,z]+nodes[1:], [Fraction(1)]*4))

    def test_quarter_turn_degree_three(self):
        # Two independent rotated squares have coordinate variance 1/3.
        a = Fraction("0.81649658092772603273")
        z = Fraction(0)
        nodes = [(x, y, z, z) for x, y in product((a, -a), repeat=2)]
        nodes += [(z, z, x, y) for x, y in product((a, -a), repeat=2)]
        weights = [Fraction(2)] * 8
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertTrue(exist["proved"], exist)
        self.assertTrue(stored["res_ok"])
        self.assertEqual(exist["equations"], 5)
        weights[0] += Fraction(1, 100)
        self.assertIsNone(verify_4d.quarter_turn_orbits(nodes, weights))
        self.assertIsNone(verify_4d.quarter_turn_orbits(nodes[:-1], weights[1:]))

    def test_quarter_turn_degree_seven(self):
        basis = verify_4d.QuarterTurnBasis(7)
        self.assertEqual(len(basis.exps), 64)
        self.assertNotIn((1, 1, 0, 0), basis.exps)
        self.assertIn((1, 1, 1, 1), basis.exps)
        self.assertEqual(basis.integrals[basis.exps.index((1, 1, 1, 1))], 0)

    def test_tesseract_degree_three_is_proved(self):
        nodes, weights = tesseract_rule(A3)
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertTrue(exist["proved"], exist)
        self.assertTrue(exist["pos"])
        self.assertTrue(stored["res_ok"])
        self.assertLess(exist["dist"], 1e-15)
        self.assertEqual(stored["quality_exact"], "PI")

    def test_wrong_rule_is_far_from_the_proven_rule(self):
        # an exact rule exists near the wrong numbers, but the stored numbers are far from it and do not satisfy the equations
        nodes, weights = tesseract_rule(Fraction(6, 10))
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertFalse(stored["res_ok"])
        self.assertGreater(stored["res_bound"], 1e-3)

    def test_pentatope_degree_two_is_proved(self):
        a = Fraction("0.118350341907227396726757197509")   # the orbit (b, b, b, b, 1 - 4 b) of the five-point rule of degree 2
        # lambda = (a, a, a, a, 1 - 4 a) has the first four coordinates a: nodes x = (a, a, a, a) and the three images
        b = 1 - 4 * a
        nodes = []
        for k in range(5):
            lam = [a] * 5
            lam[k] = b
            nodes.append(tuple(lam[:4]))
        stored, exist = verify_4d.check("pentatope", 2, nodes, [Fraction(1, 120)] * 5)
        self.assertTrue(exist["proved"], exist)
        self.assertTrue(stored["res_ok"])

    def test_rule_without_full_symmetry_is_reported(self):
        nodes, weights = tesseract_rule(A3)
        nodes[0] = tuple(v * Fraction(99, 100) for v in nodes[0])
        stored, exist = verify_4d.check("tesseract", 3, nodes, weights)
        self.assertFalse(stored["res_ok"] and exist["proved"])

    def test_singleton_degree_one(self):
        X=[(Fraction(1,8),)*4,(Fraction(-1,4),)*4]
        stored, exist=verify_4d.check("tesseract",1,X,[Fraction(32,3),Fraction(16,3)])
        self.assertTrue(stored["res_ok"] and exist["proved"], exist)
        self.assertEqual(exist["mode"],"singleton-krawczyk")
        self.assertIsNone(verify_4d.singleton_orbits("pentatope",[(Fraction(0),)*4],[Fraction(1,24)]))


    def test_exact_fmpq_and_arb_row_bound(self):
        try: import flint
        except ImportError: self.skipTest("python-flint not installed")
        from unittest.mock import patch
        X=[(Fraction(1,7),Fraction(1,5),Fraction(-1,6),Fraction(1,9))]
        X+= [tuple(-a for a in X[0])]
        orb=verify_4d.central_orbits(X,[Fraction(8)]*2)
        basis=verify_4d.CentralBasis(3)
        got=verify_4d.residual_jacobian(basis,orb,True)
        with patch.object(verify_4d,"_central_exact_fmpq",return_value=None):
            exact=verify_4d.residual_jacobian(basis,orb,True)
        self.assertEqual(got,exact)
        A=[[Fraction(1,3),Fraction(-2,7)],[Fraction(5,9),Fraction(2,3)]]
        B=[[Fraction(2,5),Fraction(1,7)],[Fraction(-1,9),Fraction(5,3)]]
        target=[sum(abs(Fraction(i==j)-sum(A[i][k]*B[k][j] for k in range(2))) for j in range(2)) for i in range(2)]
        bounds=verify_4d._arb_residual_rows(A,B,2)
        self.assertTrue(all(b>=t for b,t in zip(bounds,target)))


class StreamedIntegerTests(unittest.TestCase):
    def test_exact_dyadic_rounding(self):
        for mantissa in range(-19, 20):
            for shift in range(-8, 8):
                with self.subTest(mantissa=mantissa, shift=shift):
                    self.assertEqual(verify_4d._round_scaled_dyadic(mantissa, shift),
                                     round(Fraction(mantissa) * Fraction(2)**shift))

    def test_streamed_precise_inverse_fallback_without_rational_matrix(self):
        from unittest.mock import patch
        try:
            import flint
        except ImportError:
            self.skipTest("python-flint not installed")
        nodes = [(Fraction(1,8),)*4, (Fraction(-1,4),)*4]
        weights = [Fraction(32,3), Fraction(16,3)]
        row_bounds = verify_4d.central_integer_rows_adaptive
        residual = verify_4d.residual_jacobian
        calls = []
        def force_precise_inverse(Y, basis, orbits, unknowns, free):
            calls.append(Y)
            if len(calls) == 1:
                return [Fraction(1,4)] * len(free)
            return row_bounds(Y, basis, orbits, unknowns, free)
        def no_dense_rational_jacobian(basis, orbits, want_jac):
            self.assertFalse(want_jac)
            return residual(basis, orbits, want_jac)
        with patch.object(verify_4d, "central_integer_rows_adaptive", side_effect=force_precise_inverse), \
             patch.object(verify_4d, "residual_jacobian", side_effect=no_dense_rational_jacobian):
            stored, exist = verify_4d.check("tesseract", 1, nodes, weights)
        self.assertTrue(stored["res_ok"] and exist["proved"], exist)
        self.assertEqual(exist["mode"], "singleton-krawczyk")
        self.assertGreaterEqual(len(calls), 3)
        self.assertIsInstance(calls[1][0][0], Fraction)

    def test_streamed_precise_inverse_retains_exact_matrix_fallback(self):
        from unittest.mock import patch
        try:
            import flint
        except ImportError:
            self.skipTest("python-flint not installed")
        nodes = [(Fraction(1,8),)*4, (Fraction(-1,4),)*4]
        weights = [Fraction(32,3), Fraction(16,3)]
        row_bounds = verify_4d.central_integer_rows_adaptive
        inverse = verify_4d.precise_inverse
        row_calls = []
        inverse_calls = []
        def force_precise_inverse(Y, basis, orbits, unknowns, free):
            row_calls.append(Y)
            if len(row_calls) == 1:
                return [Fraction(1,4)] * len(free)
            return row_bounds(Y, basis, orbits, unknowns, free)
        def fail_enclosed_inverse(Js, M, *args, **kwargs):
            inverse_calls.append(Js)
            if kwargs.get("enclosed_matrix") is not None:
                raise ZeroDivisionError("synthetic interval inversion failure")
            return inverse(Js, M, *args, **kwargs)
        with patch.object(verify_4d, "central_integer_rows_adaptive", side_effect=force_precise_inverse), \
             patch.object(verify_4d, "precise_inverse", side_effect=fail_enclosed_inverse):
            stored, exist = verify_4d.check("tesseract", 1, nodes, weights)
        self.assertTrue(stored["res_ok"] and exist["proved"], exist)
        self.assertEqual(len(inverse_calls), 2)
        self.assertIsNone(inverse_calls[0])
        self.assertIsInstance(inverse_calls[1][0][0], Fraction)

    def test_exact_streamed_integer_row_bounds(self):
        import numpy as np
        try: import flint
        except ImportError: self.skipTest('python-flint not installed')
        basis=verify_4d.CentralBasis(2)
        X=[tuple(map(Fraction,p)) for p in ((Fraction(1,3),0,Fraction(1,4),0),(-Fraction(1,3),0,-Fraction(1,4),0),(0,Fraction(1,5),0,Fraction(1,7)),(0,-Fraction(1,5),0,-Fraction(1,7)),(0,0,0,0))]
        W=[Fraction(3),Fraction(3),Fraction(3),Fraction(3),Fraction(4)]
        orb=verify_4d.central_orbits(X,W)
        u=[(kind,k,j) for k,(o,v,w,g) in enumerate(orb) for kind,j in [('w',0)]+[('p',i) for i in range(o.nparam)]]
        _,J=verify_4d.residual_jacobian(basis,orb,True)
        M=len(basis.exps); free=list(range(M))
        # The test uses an arbitrary exact inverse candidate, not an actual inverse.
        Y=[[Fraction((i+1)*(j-2),11) for j in range(M)] for i in range(M)]
        a=verify_4d.central_integer_rows(Y,basis,orb,u,free,block_size=3,column_block=4,precision=12,left_precision=8)
        b=verify_4d.central_integer_rows(Y,basis,orb,u,free,block_size=3,column_block=4,precision=12,left_precision=8,cache_entries=0)
        self.assertEqual(a,b)
        for i in range(M):
            target=sum(abs(Fraction(i==j)-sum(Y[i][k]*J[k][free[j]] for k in range(M))) for j in range(M))
            self.assertGreaterEqual(a[i],target)
        F=verify_4d.central_jf(basis,orb)
        np.testing.assert_allclose(F,np.array(J,dtype=float),rtol=1e-14,atol=1e-14)
        self.assertEqual(verify_4d._dyadic_scaled_floor(flint.arb(-.625),2),-3)


if __name__ == "__main__":
    unittest.main()

