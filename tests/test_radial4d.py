"""Small exact unit fixtures for 4D radial moments, geometry, and strict proofs."""
from fractions import Fraction as F
from itertools import product, permutations
from pathlib import Path
import math
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"code")]
import build_atlas as B
import verify_4d as V
import atlas_symmetry as S
import rule_paths as R
import cubature_atlas as C

def dec(x):
    return F(str(x))

def rule(nodes,volume):
    return [[dec(v) for v in x] for x in nodes],[dec(volume/len(nodes))]*len(nodes)

def cross():
    return [tuple(s if j==i else 0 for j in range(4)) for i in range(4) for s in (-1,1)]

def simplex():
    return [(1,0,0,0),(-.25,math.sqrt(15)/4,0,0),
            (-.25,-math.sqrt(15)/12,math.sqrt(5/6),0),
            (-.25,-math.sqrt(15)/12,-math.sqrt(5/6)/2,math.sqrt(5/8)),
            (-.25,-math.sqrt(15)/12,-math.sqrt(5/6)/2,-math.sqrt(5/8))]

def cell24():
    a=1/math.sqrt(2)
    return sorted(set(tuple(s*v for s,v in zip(signs,p)) for p in permutations((a,a,0,0)) for signs in product((-1,1),repeat=4)))

class Radial4D(unittest.TestCase):
    def test_domain_constants_geometry(self):
        for dom,vol,code,dim in [('hyperball',math.pi**2/2,'B4','4d'),('sphere3',2*math.pi**2,'S3','3d')]:
            self.assertEqual(B.VOL[dom],vol)
            self.assertEqual(B.DIM[dom],4)
            self.assertEqual(R.INTRINSIC_DIMENSION[dom],dim)
            self.assertEqual(len(S.domain_maps(dom)),384)
            self.assertTrue(B.ID_RE.fullmatch(f'CA-{code}-03-8-PI-MSYM'))
        self.assertAlmostEqual(B.margin('hyperball',np.array([[.4,.4,.4,.4]])),.2)
        self.assertLess(B.margin('hyperball',np.array([[.6,.6,.6,.6]])),0)
        self.assertEqual(B.margin('sphere3',np.array([[1.,0.,0.,0.]])),0)
        self.assertLess(B.margin('sphere3',np.array([[.8,0.,0.,0.]])),0)
    def test_rational_moments(self):
        for surface,d in [(False,6),(True,4)]:
            self.assertEqual(V.radial_moment((0,0,0,0),surface),1)
            self.assertEqual(V.radial_moment((2,0,0,0),surface),F(1,d))
            self.assertEqual(V.radial_moment((2,2,0,0),surface),F(1,d*(d+2)))
            self.assertEqual(V.radial_moment((4,0,0,0),surface),F(3,d*(d+2)))
            self.assertEqual(V.radial_moment((1,1,0,0),surface),0)
    def check_rule(self,dom,n,X,W):
        self.assertLess(B.moment_residual(dom,n,np.array(X,dtype=float),np.array(W,dtype=float)),1e-14)
        st,ex=V.check(dom,n,X,W)
        self.assertTrue(st['res_ok'],st)
        self.assertTrue(ex['proved'],ex)
        self.assertTrue(ex['pos'])
        self.assertLess(ex['dist'],1e-9)
    def test_hyperball_center(self):
        self.check_rule('hyperball',1,*rule([(0,0,0,0)],math.pi**2/2))
    def test_reference_rules(self):
        for dom in ("hyperball","sphere3"):
            X,W=C.reference_rule(dom,4)
            self.assertLess(B.moment_residual(dom,5,X,W),1e-14)
            self.assertGreaterEqual(B.margin(dom,X),-1e-12)

    def test_hyperball_degree2(self):
        X=[tuple(v*math.sqrt(2/3) for v in x) for x in simplex()]
        self.check_rule('hyperball',2,*rule(X,math.pi**2/2))

    def test_hyperball_symmetric_degree3(self):
        X=[tuple(v*math.sqrt(2/3) for v in x) for x in cross()]
        self.check_rule('hyperball',3,*rule(X,math.pi**2/2))
    def test_hyperball_degree5(self):
        # 24-cell directions, one radius sqrt(3/4), plus center; normalized masses 8/9 and 1/9.
        X=[[dec(math.sqrt(3/4)*v) for v in x] for x in cell24()]+[[F(0)]*4]
        vol=math.pi**2/2
        W=[dec(vol*(8/9)/24)]*24+[dec(vol/9)]
        self.check_rule('hyperball',5,X,W)
    def test_hyperball_unsymmetric_linear(self):
        X=[[F(1,8)]*4,[F(-1,4)]*4]
        self.check_rule('hyperball',1,X,[dec(math.pi**2/3),dec(math.pi**2/6)])
    def test_hyperball_signed_or_exterior_and_boundary(self):
        vol=math.pi**2/2
        cases=[
            ([(-1,0,0,0),(1,0,0,0)],[vol/2,vol/2],"PI"),
            ([(-2,0,0,0),(2,0,0,0)],[vol/2,vol/2],"PO"),
            ([(.2,0,0,0),(.4,0,0,0)],[2*vol,-vol],"NI"),
            ([(2,0,0,0),(4,0,0,0)],[2*vol,-vol],"NO"),
        ]
        for X,W,q in cases:
            X=[[dec(v) for v in p] for p in X]
            W=[dec(v) for v in W]
            st,ex=V.check("hyperball",1,X,W)
            self.assertTrue(st["res_ok"],st)
            self.assertEqual(st["quality_exact"],q)
            self.assertTrue(ex["proved"],ex)
            self.assertEqual(ex["quality_proved"],q)
            self.assertTrue(ex["pos"] if q[0]=="P" else ex["neg"])
            self.assertLess(ex["dist"],1e-10)

    def test_signed_full_orbit(self):
        vol=math.pi**2/2
        # radius 1/2: normalized shell mass 8/3, center mass -5/3.
        X=[[dec(.5*v) for v in x] for x in cross()]+[[F(0)]*4]
        W=[dec(vol/3)]*8+[dec(-5*vol/3)]
        st,ex=V.check("hyperball",3,X,W)
        self.assertTrue(st["res_ok"],st)
        self.assertEqual(st["quality_exact"],"NI")
        self.assertTrue(ex["proved"] and ex["neg"],ex)
        self.assertEqual(ex["quality_proved"],"NI")
        self.assertLess(ex["dist"],1e-10)

    def test_sphere3_designs(self):
        vol=2*math.pi**2
        self.check_rule('sphere3',1,*rule([(1,0,0,0),(-1,0,0,0)],vol))
        self.check_rule('sphere3',2,*rule(simplex(),vol))
        self.check_rule('sphere3',3,*rule(cross(),vol))
        self.check_rule('sphere3',5,*rule(cell24(),vol))
        cube=list(product((-.5,.5),repeat=4))
        self.check_rule('sphere3',7,*rule(cross()+cube+cell24(),vol))
        phi=(1+math.sqrt(5))/2
        base=(0,.5,phi/2,1/(2*phi))
        X=cross()+cube
        for p in permutations(range(4)):
            if sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2==0:
                v=[base[i] for i in p]
                for signs in product((-1,1),repeat=3):
                    j=iter(signs)
                    X.append(tuple(next(j)*t if t else 0 for t in v))
        self.check_rule('sphere3',11,*rule(X,vol))
    def test_polygon_designs(self):
        for p in (5,7):
            if p==5:
                s=1/math.sqrt(3)
                planes=[([1,0,0,0],[0,s,s,s]),([0,1,0,0],[s,0,s,-s]),
                        ([0,0,1,0],[s,-s,0,s]),([0,0,0,1],[s,s,-s,0])]
            else:
                s=1/math.sqrt(2)
                h=.5
                planes=[([1,0,0,0],[0,1,0,0]),([0,0,1,0],[0,0,0,1]),
                        ([s,0,-h,h],[0,s,-h,-h]),([-h,h,s,0],[-h,-h,0,s]),
                        ([-s,0,-h,-h],[0,-s,h,-h]),([-h,-h,-s,0],[h,-h,0,-s])]
            X=[np.cos(2*np.pi*j/p)*np.array(u)+np.sin(2*np.pi*j/p)*np.array(v)
               for u,v in planes for j in range(p)]
            self.check_rule('sphere3',p-1,*rule(X,2*math.pi**2))

    def test_reject_perturbations(self):
        X,W=rule(cross(),2*math.pi**2)
        X[0][0]*=F(99,100)
        st,ex=V.check('sphere3',3,X,W)
        self.assertFalse(st['res_ok'])
        self.assertFalse(ex['proved'])
        X,W=rule([[.6]*4],math.pi**2/2)
        st,ex=V.check('hyperball',1,X,W)
        self.assertEqual(st['quality_exact'],'PO')
        self.assertFalse(st['res_ok'])

if __name__=='__main__':
    unittest.main()
