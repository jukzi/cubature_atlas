import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import prism_proof as p
try:
    import flint
except ImportError:
    flint=None

@unittest.skipIf(flint is None,'python-flint not installed')
class PrismProofStreamTests(unittest.TestCase):
    def test_exact_row_sums(self):
        a=flint.arb
        C=flint.arb_mat(3,3,[1,2,-1,0,1,1,-1,0,2])
        J=flint.arb_mat(3,3,[2,1,0,-1,0,3,1,2,-2])
        full=flint.arb_mat(3,3,[int(i==j) for i in range(3) for j in range(3)])-C*J
        blocks=[(0,flint.arb_mat(3,2,[J[i,j] for i in range(3) for j in range(2)])),(2,flint.arb_mat(3,1,[J[i,2] for i in range(3)]))]
        got=p.krawczyk_row_sums(C,blocks)
        self.assertEqual(got,[sum(abs(full[i,j]) for j in range(3)) for i in range(3)])
        with self.assertRaises(ValueError):p.krawczyk_row_sums(C,blocks[:1])
    def test_interval_enclosures(self):
        C=flint.arb_mat(2,2,[1,-2,3,1]);a=flint.arb
        B=flint.arb_mat(2,1,[a(1,'0.01'),a(-2,'0.02')]);D=flint.arb_mat(2,1,[a(2,'0.03'),a(1,'0.04')])
        got=p.krawczyk_row_sums(C,[(0,B),(1,D)])
        for b in (-1,1):
            J=flint.arb_mat(2,2,[a(1)+a('0.009')*b,a(2)-a('0.029')*b,a(-2)+a('0.019')*b,a(1)-a('0.039')*b]);E=flint.arb_mat(2,2,[1,0,0,1])-C*J
            for i in range(2):self.assertTrue(sum(abs(E[i,j]) for j in range(2)).upper()<=got[i].upper())

    def test_factorized_prism_rows_enclose_exact_polynomials(self):
        """Independent rational binomial formula for each factor and derivative."""
        from fractions import Fraction as F
        from math import comb
        from itertools import product

        def jacobi(n, a, b, u, v):
            value = du = dv = F(0)
            for k in range(n+1):
                c = comb(n+a, k)*comb(n+b, n-k)
                j = n-k
                value += c*u**j*v**k
                if j:
                    du += c*j*u**(j-1)*v**k
                if k:
                    dv += c*k*u**j*v**(k-1)
            return value, du, dv

        p._flint()
        n = 7
        idx = [(i,j,k) for i,j,k in product(range(n+1), repeat=3) if i+j+k <= n]
        for x,y,z in [(F(1,8),F(3,8),F(-1,4)),(F(0),F(1),F(1))]:
            def ball(q):
                return flint.arb(flint.fmpq(q.numerator,q.denominator))
            vals, grads = p.node_rows(n,idx,ball(x),ball(y),ball(z),True)
            value_only,_ = p.node_rows(n,idx,ball(x),ball(y),ball(z),False)
            for row,(i,j,k) in enumerate(idx):
                q, qa, qb = jacobi(i,0,0,x+y-1,x)
                r, ra, rb = jacobi(j,2*i+1,0,y-1,y)
                l, la, lb = jacobi(k,0,0,(z-1)/2,(z+1)/2)
                value = q*r*l
                grad = ((qa+qb)*r*l,(qa*r+q*(ra+rb))*l,q*r*(la+lb)/2)
                self.assertTrue(vals[row].contains(ball(value)))
                self.assertTrue(value_only[row].contains(ball(value)))
                for got, expected in zip(grads[row],grad):
                    self.assertTrue(got.contains(ball(expected)))
