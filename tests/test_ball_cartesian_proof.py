"""Exact low-order and rejection tests for the Cartesian ball proof."""
import math
import os
import sys
import unittest
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
import ball_cartesian_proof as bp
import ball_proof
import verify_rigorous as vr


def poly_mul(a, b):
    out = {}
    for u, x in a.items():
        for v, y in b.items():
            w = tuple(i+j for i,j in zip(u,v))
            out[w] = out.get(w,0)+x*y
    return out


def poly_pow(a, n):
    out = {(0,0,0): 1}
    for _ in range(n):
        out = poly_mul(out,a)
    return out


def factor(m, lam2, axis, s_axes):
    """Independent coefficient formula for m! times homogeneous Gegenbauer."""
    lam = Fraction(lam2,2)
    s = {(0,0,0): 1}
    for a in s_axes:
        s[tuple(2 if i==a else 0 for i in range(3))] = -1
    out = {}
    for j in range(m//2+1):
        p = m-j
        rising = math.prod((lam+t for t in range(p)),start=Fraction(1))
        c = (-1)**j*math.factorial(m)*rising*2**(m-2*j)/(math.factorial(j)*math.factorial(m-2*j))
        t = {tuple(m-2*j if i==axis else 0 for i in range(3)): c}
        for e,v in poly_mul(t,poly_pow(s,j)).items():
            out[e] = out.get(e,0)+v
    return out


def expansion(row):
    i,j,k = row
    return poly_mul(poly_mul(factor(i,1,0,(1,2)),factor(j,2*i+2,1,(2,))),factor(k,2*(i+j)+3,2,()))


def derivative(poly, axis):
    return {tuple(e[i]-(i==axis) for i in range(3)): v*e[axis] for e,v in poly.items() if e[axis]}


def evaluate(poly, p):
    return sum(v*math.prod(x**k for x,k in zip(p,e)) for e,v in poly.items())


class CartesianBallProofTests(unittest.TestCase):
    def test_equal_weight_proof_budget_uses_available_memory(self):
        # Degree 19, 882 equal-weight nodes needs 4.07M entries, slightly
        # above the old static 4M cap. Keep a real RAM guard instead.
        bp.equal_system_fits(19, 882, 1539)  # load shared memory helper
        with patch("search_memory.available_ram_bytes", return_value=8*2**30):
            self.assertTrue(bp.equal_system_fits(19, 882, 1539))
        with patch("search_memory.available_ram_bytes", return_value=256*2**20):
            self.assertFalse(bp.equal_system_fits(19, 882, 1539))
        with patch("search_memory.available_ram_bytes", return_value=None):
            self.assertFalse(bp.equal_system_fits(19, 882, 1539))

    def test_cartesian_basis_orthogonality_exact_monomials(self):
        rr = [(i,j,k) for i in range(4) for j in range(4-i) for k in range(4-i-j)]
        polys = [expansion(r) for r in rr]
        moments = dict(ball_proof.moments(6))
        for i,p in enumerate(polys):
            for j,q in enumerate(polys):
                value = sum(v*moments[e] for e,v in poly_mul(p,q).items())
                if i==j:
                    self.assertGreater(value,0)
                else:
                    self.assertEqual(value,0)
        self.assertIn((1,1,0),bp.rows(3))
        self.assertEqual(len(bp.rows(21)),946)
        self.assertEqual(len(bp.rows(25)),1547)

    def test_exact_centre_and_interval_hessian(self):
        Xq = [(Fraction(1,8),Fraction(-1,4),Fraction(3,8)),
              (Fraction(-1,4),Fraction(1,2),Fraction(1,8)),
              (Fraction(1,8),Fraction(9,8),Fraction(3,8))]
        X = np.array([[int(t*(1 << bp.EX)) for t in p] for p in Xq],dtype=object)
        factors = bp.integer_factors(X,6)
        dx = Fraction(1,1024)
        lo = np.array([[float(t-dx) for t in p] for p in Xq])
        hi = np.array([[float(t+dx) for t in p] for p in Xq])
        boxed = bp.interval_factors(lo,hi,6)
        for row in bp.rows(6):
            l = sum(row)
            p = expansion(row)
            val,g = bp.row_value_gradient(factors,row)
            gb,hb = bp.row_bounds(boxed,row,0)
            for r,x in enumerate(Xq):
                self.assertEqual(Fraction(int(val[r]),1 << (bp.EX*l)),evaluate(p,x))
                for a in range(3):
                    dp = derivative(p,a)
                    self.assertEqual(Fraction(int(g[a][r]),1 << (bp.EX*max(l-1,0))),evaluate(dp,x))
                    for corner in product((-1,1),repeat=3):
                        point = [v+dx*c for v,c in zip(x,corner)]
                        self.assertGreaterEqual(Fraction(float(gb[a,r])),abs(evaluate(dp,point)))
                        for b in range(3):
                            self.assertGreaterEqual(Fraction(float(hb[a,b,r])),abs(evaluate(derivative(dp,b),point)))

    def test_low_degree_certified_and_bad_inputs(self):
        t = Fraction(math.sqrt(3/5))
        w = Fraction(4*math.pi/18)
        X = [[t,0,0],[-t,0,0],[0,t,0],[0,-t,0],[0,0,t],[0,0,-t]]
        W = [w]*6
        stored, exist = bp.prove(3,X,W)
        self.assertEqual(vr.verdict(dict(stored=stored,exist=exist,quality="PI")),(True,True))
        self.assertLess(exist["ratio"],1)
        self.assertLess(stored["res_bound"],1e-14)
        # Exercise the actual dispatch without invoking the older generic method.
        # The six-axis example is also a product: preserve that path.
        self.assertEqual(ball_proof.check(3,X,W)[1]["mode"],"ball-product")
        with patch.object(ball_proof,"MAX_GENERIC",0), patch.object(ball_proof,"ball_product_proof",return_value=({},{"proved":False})):
            st,ex = ball_proof.check(3,X,W)
        self.assertEqual(ex["mode"],bp.MODE)
        self.assertTrue(ex["proved"])
        perturbed = [p.copy() for p in X]
        perturbed[1][0] += Fraction(1,10**15)
        self.assertIsNone(bp.exact_pairs(perturbed,W))
        self.assertFalse(bp.prove(3,perturbed,W)[1]["proved"])
        changed = W.copy()
        changed[0] += Fraction(1,10**15)
        self.assertIsNone(bp.exact_pairs(X,changed))
        changed[1] = changed[0] = w+Fraction(1,10**5)
        st,ex = bp.prove(3,X,changed)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])
        # Exact centre with a single weight variable, no fake coordinate DOFs.
        st,ex = bp.prove(1,[[0,0,0]],[Fraction(4*math.pi/3)])
        self.assertTrue(ex["proved"])
        self.assertEqual(ex["unknowns"],1)

    def test_asymmetric_free_weight_route(self):
        # A mixture of two tetrahedra with different radii and unequal
        # positive masses. Its normalized second moments are 1/5.
        X = [[a*s for s in signs] for a in (Fraction(math.sqrt(.12)),Fraction(math.sqrt(.24)))
             for signs in product((-1,1),repeat=3) if math.prod(signs)==1]
        W = [Fraction(math.pi/9)]*4 + [Fraction(2*math.pi/9)]*4
        self.assertIsNone(bp.exact_pairs(X,W))
        st,ex=bp.prove(2,X,W,central=False)
        self.assertEqual(vr.verdict(dict(stored=st,exist=ex,quality="PI")),(True,True))
        self.assertEqual(ex["equations"],10)
        self.assertEqual(ex["unknowns"],32)
        self.assertEqual(ex["mode"],"ball-cartesian-free")
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_POINTS",0), \
                patch.object(ball_proof,"ball_product_proof",return_value=({},{"proved":False})), \
                patch.object(ball_proof,"ball_generic_proof",side_effect=AssertionError("unexpected monomial route")):
            st,ex=ball_proof.check(2,X,W)
        self.assertTrue(ex["proved"])
        self.assertEqual(ex["mode"],"ball-cartesian-free")
        changed=W.copy()
        changed[0]+=Fraction(1,10**5)
        st,ex=bp.prove(2,X,changed,central=False)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])
        # These asymmetric nodes have nonzero odd-total-degree moments.
        st,ex=bp.prove(3,X,W,central=False)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])

    def test_positive_exterior_cartesian_free_route(self):
        # Mixture of tetrahedra with second moments 3/5*.04+2/5*.44=1/5;
        # the outer tetrahedron has radius sqrt(1.32)>1.
        X = [[a*s for s in signs] for a in (Fraction(1,5),Fraction(math.sqrt(.44)))
             for signs in product((-1,1),repeat=3) if math.prod(signs)==1]
        W = [Fraction(math.pi/5)]*4 + [Fraction(2*math.pi/15)]*4
        self.assertIsNone(bp.exact_pairs(X,W))
        st,ex=bp.prove(2,X,W,central=False)
        self.assertEqual(vr.verdict(dict(stored=st,exist=ex,quality="PO")),(True,True))
        self.assertEqual(ex["quality_proved"],"PO")
        self.assertTrue(ex["outside"])
        self.assertFalse(ex["inside"])
        self.assertFalse(vr.verdict(dict(stored=st,exist=ex,quality="PI"))[0])
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_POINTS",0), \
                patch.object(ball_proof,"ball_product_proof",return_value=({},{"proved":False})), \
                patch.object(ball_proof,"ball_generic_proof",side_effect=AssertionError("unexpected monomial route")):
            st,ex=ball_proof.check(2,X,W)
        self.assertTrue(ex["proved"])
        self.assertEqual(ex["mode"],"ball-cartesian-free")
        changed=W.copy()
        changed[0]+=Fraction(1,10**5)
        st,ex=bp.prove(2,X,changed,central=False)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])
        changed=X.copy()
        changed[0]=[x+Fraction(1,1000) for x in X[0]]
        st,ex=bp.prove(2,changed,W,central=False)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])

    def test_exterior_coordinate_beyond_one(self):
        # The enclosing cube must be enlarged, not incorrectly use [-1,1].
        # Exact two-node degree-one antipodal rule, completely exterior.
        X = [[Fraction(2),0,0],[-Fraction(2),0,0]]
        W = [Fraction(2*math.pi/3)]*2
        st,ex=bp.prove(1,X,W)
        self.assertEqual(vr.verdict(dict(stored=st,exist=ex,quality="PO")),(True,True))
        self.assertTrue(ex["outside"])
        with patch.object(ball_proof,"ORTHOGONAL_FIRST_POINTS",0), \
                patch.object(ball_proof,"ball_product_proof",return_value=({},{"proved":False})), \
                patch.object(ball_proof,"_orthogonal_proofs",side_effect=AssertionError("unexpected Oh route")), \
                patch.object(ball_proof,"ball_generic_proof",side_effect=AssertionError("unexpected monomial route")):
            st,ex=ball_proof.check(1,X,W)
        self.assertTrue(ex["proved"])
        self.assertEqual(ex["quality_proved"],"PO")
        # A tiny tolerance-level exterior displacement of a boundary node
        # remains on the existing fallback route, not a new PO claim.
        near=Fraction(1)+Fraction(1,10**13)
        self.assertFalse(bp.clearly_exterior(near**2))
        st,ex=bp.prove(1,[[near,0,0],[-near,0,0]],W)
        self.assertFalse(ex["proved"])
        # Check the residual bound directly for a deliberately rounded
        # centre with an exterior coordinate and a degree-four monomial.
        X = np.array([[2<<bp.EX,0,0]],dtype=object)
        W = np.array([1<<bp.EW],dtype=object)
        devx,devw=Fraction(1,10**12),Fraction(1,10**12)
        bound=bp.stored_residual(4,X,W,np.array([1]),devx,devw,central=False)
        xp=Fraction(2)+devx
        wp=Fraction(1)+devw
        vol_lo,vol_hi=(v*4/3 for v in bp.PI_FR)
        target=dict(ball_proof.moments(4))[(4,0,0)]
        truth=max(abs(wp*xp**4-target*v)/v for v in (vol_lo,vol_hi))
        self.assertGreaterEqual(Fraction(bound),truth)

    def test_asymmetric_exact_equal_weight_route(self):
        # A regular tetrahedron of radius sqrt(3/5) is a 2-rule for
        # the ball with four identical weights, but has nonzero xyz
        # moment and therefore is not antipodal or a degree-3 rule.
        t = Fraction(math.sqrt(1/5))
        X = [[t*s for s in signs] for signs in product((-1,1), repeat=3)
             if math.prod(signs)==1]
        W = [Fraction(math.pi/3)]*4
        self.assertIsNone(bp.exact_pairs(X,W))
        st,ex = bp.prove_equal(2,X,W)
        self.assertEqual(vr.verdict(dict(stored=st,exist=ex,quality="PI")),(True,True))
        self.assertEqual(ex["equations"],9)
        self.assertEqual(ex["unknowns"],12)
        self.assertTrue(ex["equal_weights_proved"])
        self.assertLess(ex["dist"],1e-12)
        self.assertLess(ex["ratio"],1)
        with patch.object(ball_proof,"ball_product_proof",return_value=({},{"proved":False})), \
                patch.object(ball_proof,"ball_generic_proof",side_effect=AssertionError("unexpected generic route")):
            st,ex=ball_proof.check(2,X,W)
        self.assertEqual(ex["mode"],"ball-cartesian-equal")
        self.assertTrue(ex["proved"])
        # Unequal weights, nonzero odd moments and inaccurate interior
        # coordinates must not be accepted by the fixed-weight fallback.
        changed = W.copy()
        changed[0] += Fraction(1,10**15)
        self.assertFalse(bp.prove_equal(2,X,changed)[1]["proved"])
        # Eight distinct nodes give enough coordinate variables for a
        # putative degree-3 system. Their two tetrahedral shells have
        # the correct degree-2 moments but a strictly positive xyz
        # moment, so checking only the even rows would miss the error.
        X8=[[a*s for s in signs] for a in (Fraction(math.sqrt(.15)), Fraction(1,2))
            for signs in product((-1,1), repeat=3) if math.prod(signs)==1]
        W8=[Fraction(math.pi/6)]*8
        self.assertTrue(bp.prove_equal(2,X8,W8)[1]["proved"])
        st,ex=bp.prove_equal(3,X8,W8)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])
        self.assertEqual(ex["reason"],"stored monomial residual too large")
        bad = [p.copy() for p in X]
        bad[0][0] += Fraction(1,10**4)
        st,ex=bp.prove_equal(2,bad,W)
        self.assertFalse(st["res_ok"])
        self.assertFalse(ex["proved"])
        bad[0][0]=Fraction(2)
        self.assertFalse(bp.prove_equal(2,bad,W)[1]["proved"])


if __name__ == "__main__":
    unittest.main()
