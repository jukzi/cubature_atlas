"""Exact polynomial, interval-bound and dispatch tests for O_h ball proofs."""
import math
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/subdir) for subdir in ('tools', 'code')]
import ball_oh_proof as oh
import ball_cartesian_proof as central
import ball_proof
import verify_rigorous as vr
from verify_sphere import PI_FR


def mul(a,b):
    p={}
    for u,x in a.items():
        for v,y in b.items():
            w=tuple(i+j for i,j in zip(u,v))
            p[w]=p.get(w,0)+x*y
    return p


def cartesian(poly):
    return {tuple(2*i for i in u):v for u,v in poly.items()}


def derivative(poly,i):
    return {tuple(k-(j==i) for j,k in enumerate(u)):v*u[i] for u,v in poly.items() if u[i]}


def ev(poly,p):
    return sum(v*math.prod(x**k for x,k in zip(p,u)) for u,v in poly.items())


class OctahedralBallProofTests(unittest.TestCase):
    def test_integer_projection_matches_rational_projection(self):
        # Independent rational partial sums, including mixed e2/e3 terms.
        for a,b in [(0,0),(2,1),(4,1),(3,3)]:
            l=4*a+6*b
            p=oh.mul(oh.power(oh.E2,a),oh.power(oh.E3,b))
            h=p
            c=F(1)
            E=oh.ONE
            for j in range(1,l//2+1):
                p=oh.laplacian(p)
                E=oh.mul(E,oh.E1)
                c=-c/F(2*j*(2*l-2*j+1))
                h=oh.add(h,oh.scale(oh.mul(E,p),c))
            self.assertEqual(oh.harmonic(a,b),oh.primitive(h))

    def test_exact_basis_high_degree(self):
        # Exhaustive high-degree construction on main; the unit tests retain
        # exact low-degree orthogonality and the p=21/25 dimension checks.
        self.assertEqual(len(oh.invariant_rows(51)), 640)

    def test_exact_basis(self):
        for n,M in [(3,2),(9,11),(21,67),(25,102)]:
            rows=oh.invariant_rows(n)
            self.assertEqual(len(rows),M)
        for l,group in oh.harmonic_basis(25):
            for i,(h,norm) in enumerate(group):
                self.assertFalse(oh.laplacian(h))
                self.assertGreater(norm,0)
                for g,_ in group[:i]:
                    self.assertEqual(oh.sphere_inner(h,g,l),0)
        # Independent exact ball integration of the complete low-degree basis.
        moments=dict(ball_proof.moments(18))
        polys=[]
        for l,k,h,coeff,den,e in oh.invariant_rows(9):
            p={}
            for j,c in enumerate(coeff):
                v=oh.scale(oh.power(oh.E1,j),F(c,den))
                p=oh.add(p,v)
            p=cartesian(mul(h,p))
            polys.append(p)
            self.assertEqual(sum(v*moments[u] for u,v in p.items()),1 if l==0 and k==0 else 0)
        for i,p in enumerate(polys):
            for j,q in enumerate(polys):
                value=sum(v*moments[u] for u,v in mul(p,q).items())
                if i==j:
                    self.assertGreater(value,0)
                else:
                    self.assertEqual(value,0)

    def test_center_and_global_bounds(self):
        # Exact centre and rational corners, including centre and axis cases.
        pts=[(F(0),F(0),F(0)),(F(1,8),F(1,4),F(3,8)),(F(1,2),F(0),F(0))]
        X=np.array([[int(t*(1 << oh.EX)) for t in p] for p in pts],dtype=object)
        powers=[[np.array([int(t)**e for t in X[:,a]],dtype=object) for e in range(13)] for a in range(3)]
        dx=F(1,1024)
        # Use the simple conservative upper radius bound 1 for every corner.
        upper_r=np.ones(len(pts))
        for l,g in oh.harmonic_basis(12):
            for h,norm in g:
                P=cartesian(h)
                V,G=oh.center_h(h,l,powers)
                v,grad,hess=oh.harmonic_bounds(l,norm,upper_r)
                for r,p in enumerate(pts):
                    self.assertEqual(V[r],ev(P,p))
                    for i in range(3):
                        self.assertEqual(G[i][r],ev(derivative(P,i),p))
                    for signs in product((-1,1),repeat=3):
                        q=[x+dx*c for x,c in zip(p,signs)]
                        self.assertGreaterEqual(F(float(v[r])),abs(ev(P,q)))
                        for i in range(3):
                            self.assertGreaterEqual(F(float(grad[i,r])),abs(ev(derivative(P,i),q)))
                            for j in range(3):
                                self.assertGreaterEqual(F(float(hess[i,j,r])),abs(ev(derivative(derivative(P,i),j),q)))

    def test_radial_taylor_bounds(self):
        pts=[(F(0),F(0),F(0)),(F(1,8),F(1,4),F(3,8))]
        dx=F(1,1024)
        ss=[sum(x*x for x in p) for p in pts]
        ds=np.array([vr.frac_hi(sum(2*abs(x)*dx+dx*dx for x in p)) for p in pts])
        xmax=np.array([[vr.frac_hi(abs(x)+dx) for x in p] for p in pts]).T
        for l,k in [(0,5),(4,4),(12,2)]:
            coeff,den=oh.radial_jacobi(l,k)
            jets=oh.radial_centers(coeff,den,ss)
            vb,gb,hb=oh.radial_bounds(jets,ds,xmax)
            poly={}
            for j,c in enumerate(coeff):
                poly=oh.add(poly,oh.scale(oh.power(oh.E1,j),F(c,den)))
            p=cartesian(poly)
            for r,x in enumerate(pts):
                for signs in product((-1,1),repeat=3):
                    q=[a+dx*b for a,b in zip(x,signs)]
                    self.assertGreaterEqual(F(float(vb[r])),abs(ev(p,q)))
                    for i in range(3):
                        self.assertGreaterEqual(F(float(gb[i,r])),abs(ev(derivative(p,i),q)))
                        for j in range(3):
                            self.assertGreaterEqual(F(float(hb[i,j,r])),abs(ev(derivative(derivative(p,i),j),q)))

    def test_memory_budget_and_degree_stream(self):
        # Actual #2601 layout formerly exceeded the four-million-entry cap.
        # Neither the test nor the workspace check allocates the real matrix.
        import search_memory
        with patch.object(search_memory, "available_ram_bytes", return_value=8 * 2**30):
            self.assertTrue(oh.invariant_system_fits(79, 717, 2128, 2464))
        with patch.object(search_memory, "available_ram_bytes", return_value=2**30):
            self.assertFalse(oh.invariant_system_fits(79, 717, 2128, 2464))
        with patch.object(search_memory, "available_ram_bytes", return_value=None):
            self.assertFalse(oh.invariant_system_fits(79, 717, 2128, 2464))
        rows = oh.invariant_rows(25)
        seen = {}
        for l, by_k in oh.degree_groups(rows):
            for k, members in by_k.items():
                for j, r in members:
                    self.assertEqual((l, k), r[:2])
                    self.assertNotIn(j, seen)
                    seen[j] = r
        self.assertEqual([seen[j] for j in range(len(rows))], rows)

    def test_integer_radial_jet(self):
        for ss in ([F(0), F(123456789, 2**120), F(63, 64), F(1, 16)],
                   [F(1, 3), F(2, 7)]):
            for l, k in ((0, 0), (0, 7), (12, 9), (24, 4)):
                c, den = oh.radial_jacobi(l, k)
                exact = []
                while c:
                    exact.append([oh.poly_value(c, den, s) for s in ss])
                    c = oh.derivative(c)
                coeff, den = oh.radial_jacobi(l, k)
                self.assertEqual(oh.radial_centers(coeff, den, ss), exact)
                self.assertEqual(oh.radial_centers(coeff, den, ss, max_order=1), exact[:2])

    def test_streamed_inverse_defect_contains_exact_rational_product(self):
        rng = np.random.default_rng(42)
        jm = rng.normal(size=(6, 6)) + np.eye(6) * 5
        jr = rng.random((6, 6)) * 1e-8
        C = np.linalg.inv(jm)
        af, rf, cf = (np.vectorize(F, otypes=[object])(a) for a in (jm, jr, C))
        for size in (1, 2, 5, 6):
            bound = oh.inverse_defect_rows(jm, jr, C, block_size=size)
            exact = np.sum(np.abs(np.eye(6, dtype=int) - cf @ af) + np.abs(cf) @ rf,
                           axis=1)
            for b, e in zip(bound, exact):
                self.assertGreaterEqual(F(float(b)), e)

    def test_exact_orbits_proof_and_dispatch(self):
        x=F(str(math.sqrt(3/5)))
        w=(PI_FR[0]+PI_FR[1])/9
        X=[tuple(s*x if j==i else F(0) for j in range(3)) for i in range(3) for s in (-1,1)]
        W=[w]*6
        self.assertIsNotNone(oh.exact_orbits(X,W))
        self.assertIsNone(oh.exact_orbits(X[:-1],W[:-1]))
        self.assertIsNone(oh.exact_orbits(X,W[:-1]+[w+F(1,10**18)]))
        self.assertIsNone(oh.exact_orbits(X[:-1]+[X[0]],W))
        self.assertIsNone(oh.exact_orbits([(F(0),F(0))],[w]))
        self.assertFalse(oh.prove(3,[],[])[1]['proved'])
        self.assertFalse(oh.prove(3,X,[w+F(1,1000)]*6)[1]['proved'])
        st,ex=oh.prove(3,X,W)
        self.assertEqual(vr.verdict(dict(stored=st,exist=ex,quality='PI')),(True,True))
        self.assertLess(ex['ratio'],1)
        # The existing product proof is still preferred. Force the central
        # system-size branch to exercise the exact O_h route independently.
        self.assertEqual(ball_proof.check(3,X,W)[1]['mode'],'ball-product')
        with patch.object(ball_proof,'MAX_GENERIC',0),patch.object(ball_proof,'ball_product_proof',return_value=({},dict(proved=False))),patch.object(central,'MAX_SYSTEM',0):
            st,ex=ball_proof.check(3,X,W)
            self.assertEqual(ex['mode'],oh.MODE)
            self.assertTrue(ex['proved'])
        self.assertTrue(oh.prove(1,[(F(0),F(0),F(0))],[F(4*math.pi/3)])[1]['proved'])

if __name__=='__main__':
    unittest.main()
