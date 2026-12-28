"""Tests of exact group invariants and chart enclosures."""
import os
import sys
import unittest
from fractions import Fraction
import numpy as np
from scipy.special import eval_legendre

sys.path.insert(0,os.path.join(os.path.dirname(os.path.dirname(__file__)),"tools"))
import sphere_icosahedral_proof as s


class IcoTests(unittest.TestCase):
    def test_exact_rotation_group_and_invariant_values(self):
        V,G,values = s.group()
        self.assertEqual(len(V),12)
        self.assertEqual(len(G),60)
        self.assertEqual(values,(Fraction(132,25),Fraction(988,625),Fraction(12852,3125)))
        self.assertEqual(len({s.mm(g,G[3]) for g in G}),60)
        self.assertEqual(set(s.mm(g,G[3]) for g in G),set(G))

    def test_chart_derivative_at_rational_point(self):
        V,G,values = s.group()
        vert = s.normalized_vertices(V)
        q = [Fraction(1,5),Fraction(-1,4),Fraction(9,10)]
        u = [Fraction(1,6),Fraction(1,5),Fraction(1,100),Fraction(-1,100)]
        F,J,p = s.system([s.const(v) for v in u],[s.const(v) for v in q],(0,1),vert,values)
        x = np.array([s.midpoint(a) for a in vert[0]])
        self.assertAlmostEqual(np.linalg.norm(x),1)
        Vn=np.array([[s.midpoint(c) for c in v] for v in vert])
        def f(u):
            x=np.array(q,dtype=float)
            x[:2]+=u[2:]
            x/=np.linalg.norm(x)
            return np.array([12*u[0]+60*u[1]-4*np.pi]+[12*u[0]*float(k)+60*u[1]*eval_legendre(l,Vn@x).sum() for l,k in zip((6,10,12),values)])
        h=1e-6
        uf=np.array(u,dtype=float)
        self.assertTrue(np.allclose([s.midpoint(a) for a in F],f(uf),atol=1e-12))
        fd=np.column_stack([(f(uf+h*e)-f(uf-h*e))/(2*h) for e in np.eye(4)])
        self.assertTrue(np.allclose(np.array([[s.midpoint(a) for a in row] for row in J]),fd,rtol=1e-7,atol=1e-6))
        self.assertIsNone(s.prove(14,[[Fraction(0)]*3]*72,[Fraction(1)]*72))
        self.assertIsNone(s.prove(15,[[Fraction(0)]*3]*72,[Fraction(1)]*72))


if __name__=="__main__":
    unittest.main()
