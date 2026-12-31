"""Regression tests for the faster, rigorously bounded 4D proof kernels."""
from fractions import Fraction as F
import numpy as np
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import verify_4d as V


def unknowns(orbits):
    return [(kind,k,j) for k,(o,v,w,g) in enumerate(orbits)
            for kind,j in [('w',0)]+[('p',i) for i in range(o.nparam)]]


class Verify4DPerformanceTests(unittest.TestCase):
    def test_factored_lipschitz_row_bound_is_identical(self):
        # Include signed hyperball weights and multiple orbit points.
        x=(F(1,3),F(1,5),F(1,7),F(1,11))
        X=[x,tuple(-v for v in x),(F(0),)*4]
        W=[F(5),F(5),F(-1)]
        orb=V.central_orbits(X,W)
        b=V.CentralBasis(4)
        u=unknowns(orb)
        kap=F(5);radius=F(1,2**91)
        g1,h=b.bounds(1+kap*radius)
        free=list(range(len(u)))[1:]  # omit one weight column
        old=[F(0)]*len(g1)
        for i in free:
            kind,k,j=u[i]
            o,vals,w,g=orb[k]
            N=len(o.points)
            dm=F(1) if kind=="w" else max(abs(o.points[t][1][c][j]) for t in range(N) for c in range(b.ncoord))
            for m in range(len(old)):
                if kind=="w": old[m]+=N*g1[m]*kap*radius
                else:old[m]+=radius*N*g1[m]*dm+(abs(w)+radius)*N*h[m]*dm*kap*radius
        self.assertEqual(V.lipschitz_rows("hyperball",b,orb,u,free,radius,kap,g1,h),old)

    def test_integer_residual_matches_rational_centre(self):
        # Mixed decimal/rational and refined dyadic centres, signed weights,
        # zero coordinates, and a singleton at the origin.
        x=(F(1,3),F(-17,10**18),F(1,2**140),F(7,11))
        X=[x,tuple(-v for v in x),(F(0),)*4]
        W=[F(5,13),F(5,13),F(-1,17)]
        for b,orb in [(V.CentralBasis(5),V.central_orbits(X,W)),
                      (V.GeneralBoxBasis(5),V.singleton_orbits("hyperball",X,W))]:
            b.integrals=[V.radial_moment(a,False) for a in b.exps]
            reference,_=V._central_exact_fmpq(b,orb,True)
            self.assertEqual(V._central_integer_residual(b,orb),reference)
            self.assertEqual(V.residual_jacobian(b,orb,False),(reference,None))

        # LCM safety guard changes only the evaluation path, not the result.
        huge=[(F(1,2**520),F(1,3),F(0),F(0))]
        b=V.GeneralBoxBasis(2)
        orb=V.singleton_orbits("tesseract",huge,[F(16)])
        reference,_=V._central_exact_fmpq(b,orb,True)
        self.assertIsNone(V._central_integer_residual(b,orb))
        self.assertEqual(V.residual_jacobian(b,orb,False),(reference,None))

    def test_exact_jacobian_quantization_and_row_bounds(self):
        import random
        rng=random.Random(384)
        X=[tuple(F(rng.randrange(-50,51),d) for d in (71,10**18,2**140,103))
           for _ in range(5)]
        X[0]=(F(0),F(1,2**300),F(-1,7),F(0))
        W=[F(-3,7),F(1,10**18),F(1,2**200),F(8,3),F(17,11)]
        for b,orb in [(V.GeneralBoxBasis(2),V.singleton_orbits("hyperball",X,W)),
                      (V.CentralBasis(2),V.central_orbits(X+[tuple(-v for v in x) for x in X],W+W))]:
            M=len(b.exps)
            u=unknowns(orb)
            free=rng.sample(range(len(u)),M)
            _,J=V.residual_jacobian(b,orb,True)
            Y=[[F(rng.randrange(-30,31)*2**(i%3*70),rng.randrange(1,17))
                for j in range(M)] for i in range(M)]
            oracle=[sum(abs(F(i==j)-sum(Y[i][k]*J[k][free[j]] for k in range(M)))
                        for j in range(M)) for i in range(M)]
            for precision in (-4,0,96,180):
                scale=F(2)**precision
                B,bsum=V._central_exact_integer_columns(b,orb,u,free,precision)
                self.assertEqual([[int(B[i,j]) for j in range(M)] for i in range(M)],
                                 [[(J[i][j]*scale).__floor__() for j in free] for i in range(M)])
                self.assertEqual(bsum,sum(abs(int(B[i,j])) for i in range(M) for j in range(M)))
                bound=V.central_integer_rows(Y,b,orb,u,free,block_size=3,column_block=4,precision=precision)
                self.assertTrue(all(v>=t for v,t in zip(bound,oracle)))
        orb=V.singleton_orbits("tesseract",[(F(1,2**520),F(0),F(0),F(1,3))],[F(16)])
        b=V.GeneralBoxBasis(1)
        self.assertIsNone(V._central_exact_integer_columns(b,orb,unknowns(orb),list(range(5)),96))

    def test_exact_streamed_singleton_float_bounds(self):
        X=[(F(1,3),F(1,5),F(1,7),F(1,11)),(F(-1,4),F(-1,5),F(1,8),F(-1,9))]
        W=[F(5),F(11)]
        b=V.GeneralBoxBasis(1)
        orb=V.singleton_orbits("tesseract",X,W)
        u=unknowns(orb)
        _,J=V.residual_jacobian(b,orb,True)
        M=len(b.exps)
        free=[0,2,4,6,9]
        # Include scaled values outside int64; the exact arbitrary-integer
        # quantizer must enclose the true binary64 preconditioner.
        Y=np.array([[float((i-j)/(j+3))*2.0**(i*5) for j in range(M)] for i in range(M)])
        Yq=[[F(float(v)) for v in row] for row in Y]
        expected=[sum(abs(F(i==j)-sum(Yq[i][k]*J[k][free[j]] for k in range(M))) for j in range(M)) for i in range(M)]
        rows=V.central_integer_rows(Y,b,orb,u,free,block_size=3,column_block=2)
        self.assertTrue(all(g>=e for g,e in zip(rows,expected)))
        self.assertEqual(rows,V.central_integer_rows(Yq,b,orb,u,free,block_size=3,column_block=2))
        np.testing.assert_allclose(V.central_jf(b,orb),np.array(J,dtype=float),rtol=1e-14,atol=1e-14)

    def test_ill_conditioned_exact_matrix_is_not_rejected_by_float_estimate(self):
        matrix=[[F(1),F(1)],[F(1),F(1)+F(1,2**45)]]
        a=np.array(matrix,dtype=float)
        indices,_=V.approximate_inverse(a,2,2)
        self.assertIsNone(indices)
        indices,approx=V.approximate_inverse(a,2,2,allow_precise=True)
        self.assertEqual(indices,[0,1])
        self.assertIsNone(approx)
        exact=V.precise_inverse(matrix,2)
        self.assertLess(max(V._arb_residual_rows(exact,matrix,2)),F(1,4))
        with self.assertRaises(ZeroDivisionError):
            V.precise_inverse([[F(1),F(1)],[F(1),F(1)]],2)

    def test_arb_float_is_exact(self):
        import flint
        values=[0.1,-0.1,0.,float.fromhex("0x0.0000000000001p-1022"),float.fromhex("0x1.fffffffffffffp1023")]
        with flint.ctx.workprec(180):
            for x in values:
                a=V._aq(x)
                self.assertTrue(a.is_exact())
                self.assertTrue(a.contains(flint.fmpq(*x.as_integer_ratio())))
                self.assertEqual(a,V._aq(F(x)))


if __name__=="__main__":
    unittest.main()
