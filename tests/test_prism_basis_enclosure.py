"""Outward centered prism basis interval tests."""
from pathlib import Path
import importlib.util
import itertools
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import prism_proof as P
import prism_basis_enclosure as E


@unittest.skipUnless(importlib.util.find_spec("flint"),"python-flint not installed")
class CenteredPrismBasisTests(unittest.TestCase):
    def setUp(self):
        self.A=P._flint().arb
        self.one,self.zero=self.A(1),self.A(0)

    def test_degree_55_tight_enclosures_contain_corner_values_and_gradients(self):
        A=self.A
        # Include near-vertex, near-edge, interior and both coordinate-axis
        # limits. Values lie in the actual prism reference triangle.
        for cx,cy in [(1e-6,1e-6),(.01,.98),(.6,.399999),(.333333,.333333),
                      # Exact binary64 node coordinates sampled from q55/11196
                      # and q53/9952 (near-vertex and minimum-margin nodes).
                      (1.1378075672448688e-5,.9999481012669282),
                      (7.071428142015558e-7,.392736564346196),
                      (4.848557805947868e-6,.9999522421032481),
                      (2.558291140686108e-6,.04018576537844188)]:
            x,y=A(cx,1e-13),A(cy,1e-13)
            q,r=E.centered_triangle_basis(55,x,y,self.one,self.zero)
            oldq,oldr=P.triangle_basis(55,x,y,self.one,self.zero)
            oldmax=max(float((oldq[i]*oldr[i][j]).v.rad()) for i in range(56) for j in range(56-i))
            newmax=max(float((q[i]*r[i][j]).v.rad()) for i in range(56) for j in range(56-i))
            self.assertLess(newmax,oldmax/1e5)
            for sx,sy in itertools.product((-1,1),repeat=2):
                # Exact dyadic values strictly inside the given input box.
                px=x.mid()+sx*x.rad().lower()/2
                py=y.mid()+sy*y.rad().lower()/2
                dq,dr=P.triangle_basis(55,px,py,self.one,self.zero)
                for i in range(56):
                    for j in range(56-i):
                        f=q[i]*r[i][j]
                        ref=dq[i]*dr[i][j]
                        for attr in ("v","x","y"):
                            self.assertTrue(getattr(f,attr).contains(getattr(ref,attr)),
                                            (cx,cy,i,j,attr))
            # Direct recurrence contains a broad dependency envelope. The
            # tighter enclosure is checked also against samples independently
            # evaluated using Arb's Jacobi polynomial derivative identities.
            for i,j in [(0,55),(2,40),(15,30),(40,15)]:
                u=2*y.mid()-1
                a=2*i+1
                value=u.jacobi_p(j,a,0)
                grad=(j+a+1)*u.jacobi_p(j-1,a+1,1)
                self.assertTrue(r[i][j].v.overlaps(value))
                self.assertTrue(r[i][j].y.overlaps(grad))

    def test_legendre_endpoints_and_center(self):
        for z0 in (-.999999,0.,.999999,.9999716483038857,.9999515490932374):
            z=self.A(z0,1e-13)
            old=P.legendre_z(55,z,self.one,self.zero)
            new=E.centered_legendre_z(55,z,self.one,self.zero)
            if z0:
                self.assertLess(float(new[55][1].rad()),float(old[55][1].rad())/1e8)
            for sign in (-1,1):
                p=z.mid()+sign*z.rad().lower()/2
                direct=P.legendre_z(55,p,self.one,self.zero)
                for n,(v,g) in enumerate(new):
                    self.assertTrue(v.contains(direct[n][0]))
                    self.assertTrue(g.contains(direct[n][1]))
                    self.assertTrue(v.overlaps(p.legendre_p(n)))

    def test_point_and_low_degree_shortcuts(self):
        # At exact point inputs the original routine is retained, including
        # degenerate faces/vertices where no rational-coordinate division
        # is permissible.
        for x,y in [(self.zero,self.one),(self.one,self.zero)]:
            for n in (1,55):
                new=E.centered_triangle_basis(n,x,y,self.one,self.zero)
                old=P.triangle_basis(n,x,y,self.one,self.zero)
                for nlist,olist in [(new[0],old[0])]+list(zip(new[1],old[1])):
                    for f,g in zip(nlist,olist):
                        self.assertTrue(f.v.overlaps(g.v))
                        self.assertTrue(f.x.overlaps(g.x))
                        self.assertTrue(f.y.overlaps(g.y))

if __name__=="__main__":
    unittest.main()
