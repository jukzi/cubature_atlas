"""Small independent tests of the complete proper-icosahedral proof."""
import json
import math
import os
import sys
import unittest
from unittest.mock import patch
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
import sphere_icosahedral_generic_proof as proof
from sphere_icosahedral_proof import group
from flint import arb, ctx


def vertices(orientation=(0,1,2)):
    V, _, _ = group()
    x = np.array([[float(q.a)+float(q.b)*math.sqrt(5) for q in v] for v in V])
    x /= np.linalg.norm(x,axis=1)[:,None]
    x = x[:,orientation]
    return [[Fraction(float(v)) for v in row] for row in x], [Fraction(4*math.pi/12)]*len(x)


class GenericIcoTests(unittest.TestCase):
    def test_exact_invariant_dimensions(self):
        ds = proof.dimensions(131)
        # Independent Hilbert-series count, (1+t^15)/((1-t^6)(1-t^10)).
        for p,k in enumerate(ds):
            self.assertEqual(k,sum(6*a+10*b+15*c==p
                                   for a in range(p//6+1) for b in range(p//10+1)
                                   for c in (0,1)))
        self.assertEqual(sum(ds[:45]),34)
        self.assertEqual(sum(ds[:76]),97)
        self.assertGreater(sum(ds),120)

    def test_memory_guard_uses_current_available_ram(self):
        # Import via the same helper path as the real solver.
        proof.memory_fits(131, 290, 6000, 588)
        with patch("search_memory.available_ram_bytes", return_value=64*1024**2):
            self.assertFalse(proof.memory_fits(131, 290, 6000, 588))
            X,W=vertices()
            self.assertIsNone(proof.prove(5,X,W))
        with patch("search_memory.available_ram_bytes", return_value=8*1024**3):
            self.assertTrue(proof.memory_fits(131, 290, 6000, 588))

    def test_positive_known_rule_both_orientations(self):
        for orientation in ((0,1,2),(1,0,2)):
            X,W=vertices(orientation)
            old=ctx.prec
            ans=proof.prove(5,X,W)
            self.assertEqual(ctx.prec,old)
            self.assertIsNotNone(ans)
            self.assertEqual(ans["mode"],proof.MODE)
            self.assertEqual(ans["equations"],1)
            self.assertEqual(ans["quality_proved"],"PI")
            self.assertLess(ans["contraction"],1)
            self.assertLess(ans["dist"],1e-10)
            self.assertLess(ans["res_bound"],1e-11)

    def test_tampered_coordinate_weight_and_degree(self):
        X,W=vertices()
        x=[v[:] for v in X]
        x[0][0]+=Fraction(1,1000)
        norm=math.sqrt(sum(float(v)**2 for v in x[0]))
        x[0]=[Fraction(float(v)/norm) for v in x[0]]
        self.assertIsNone(proof.prove(5,x,W))
        w=W[:]
        w[0]+=Fraction(1,1000)
        self.assertIsNone(proof.prove(5,X,w))
        self.assertIsNone(proof.prove(5,X,[v+Fraction(1,1000) for v in W]))
        self.assertIsNone(proof.prove(5,X,[-W[0]]+W[1:]))
        self.assertIsNone(proof.prove(6,X,W))

    def test_interval_legendre_derivative(self):
        old=ctx.prec
        try:
            ctx.prec=128
            b=arb("0.3 +/- 0.04")
            p,d=proof.legendre(b,3)
            for x in (Fraction(26,100),Fraction(3,10),Fraction(34,100)):
                self.assertTrue(p.contains(proof.A((5*x**3-3*x)/2)))
                self.assertTrue(d.contains(proof.A((15*x**2-3)/2)))
        finally:
            ctx.prec=old

    def test_bernstein_box_encloses_sampled_chart_jacobian(self):
        # An arbitrary generic orbit, with two free coordinates plus weight.
        # Test all derivative columns at exact interior chart samples, and
        # compare the wide naive interval recurrence at a high-degree row.
        from flint import ctx
        old=ctx.prec
        try:
            ctx.prec=256
            G=proof.exact_group((0,1,2))
            Gb=[[[proof.algebraic(q) for q in row] for row in g] for g in G]
            Xq=[[Fraction(2,7), Fraction(3,7), Fraction(6,7)]]
            rep=dict(i=0,axis=None,chart=(0,1),images=tuple(range(60)))
            rows=[(0,(1,0,0)),(6,(1,3,7)),(14,(2,-5,1))]
            u=[arb('0.01').mid(),arb(0),arb(0)]
            rho=arb('0.000001').upper()
            _,J,_=proof.evaluate(rows,[rep],Xq,Gb,u)
            box=[a+arb(0,rho) for a in u]
            JB,_=proof.jacobian_box(rows,[rep],Xq,Gb,J,box,rho)
            for i in (-1,0,1):
                for j in (-1,0,1):
                    sample=[u[0]+rho*i/2,rho*j/2,rho*(i-j)/3]
                    _,Js,_=proof.evaluate(rows,[rep],Xq,Gb,sample)
                    for row in range(len(rows)):
                        for col in range(len(u)):
                            self.assertTrue(JB[row,col].contains(Js[row,col]))
        finally:
            ctx.prec=old

    def test_existing_icosahedral_72(self):
        # Independent test on an existing locked, nontrivial orbit union.
        from pathlib import Path
        from rule_io import unpack_rule
        root=Path(__file__).resolve().parents[1]
        path=root/"rules/literature/2d/sphere/asym/mclaren_1963/CA-S2-14-72-PI-PHN.json"
        rule=unpack_rule(json.loads(path.read_text(),parse_float=Fraction))
        ans=proof.prove(rule["degree"],rule["nodes"],rule["weights"])
        self.assertIsNotNone(ans)
        self.assertEqual(ans["equations"],4)
        self.assertLess(ans["res_bound"],1e-11)

    def test_missing_duplicate_unrelated_orbit(self):
        X,W=vertices()
        self.assertIsNone(proof.prove(5,X[:-1],W[:-1]))
        self.assertIsNone(proof.prove(5,X[:-1]+[X[0]],W))
        self.assertIsNone(proof.prove(5,[],[]))
        cube=[[Fraction(a,2),Fraction(b,2),Fraction(c,2)]
              for a in (-1,1) for b in (-1,1) for c in (-1,1)]
        self.assertIsNone(proof.prove(3,cube,[Fraction(1)]*8))
        self.assertIsNone(proof.prove(5,[[Fraction(0)]*3]*12,W))


if __name__=="__main__":
    unittest.main()
