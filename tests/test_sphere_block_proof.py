"""Rigorous low-workspace full S² Krawczyk regression tests."""
from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import verify_rigorous as vr
import verify_sphere as vs
import sphere_block_proof as sb


class BlockSphereTests(unittest.TestCase):
    def setUp(self):vs.bind(vr)

    def test_radius_compression_outward(self):
        r=np.array([0.,1e-300,1e-45,1.234567890123e-14,1.234567890123])
        out=sb.outward_radius32(r)
        self.assertEqual(out.dtype,np.float32)
        self.assertTrue(np.all(out.astype(np.float64)>=r))
        self.assertEqual(out[0],0.)

    def test_exact_centre_row_bound(self):
        rng=np.random.default_rng(42)
        J=rng.normal(size=(8,11));Jr=rng.random(J.shape)*1e-14
        free,B=sb.column_inverse(J)
        self.assertIsNotNone(free)
        self.assertLess(np.max(np.abs(J[:,free]@B-np.eye(8))),1e-12)
        s=sb.row_sums_abs(B,vr)
        q=sb.centre_rows(J,sb.outward_radius32(Jr),free,B,s,vr)
        for i in range(len(J)):
            exact=F(0)
            for j in range(len(J)):
                mid=sum(F(float(J[i,l]))*F(float(B[k,j])) for k,l in enumerate(free))
                radius=sum(F(float(Jr[i,l]))*abs(F(float(B[k,j]))) for k,l in enumerate(free))
                exact+=abs(F(int(i==j))-mid)+radius
            self.assertGreaterEqual(F(float(q[i])),exact)

    def test_variation_rows_dominate_dense_formula(self):
        R=4;m=12;rho=2e-12
        rng=np.random.default_rng(9);sA=rng.random(m)*10
        Wr=rng.random(R)+.1;counts=np.ones(R);cn=rng.random((R,2))+1
        tcol={(i,j):R+2*i+j for i in range(R) for j in range(2)}
        ls=np.arange(12,dtype=float)
        G=ls*np.sqrt((2*ls+1)/(4*math.pi))*(1+1e-9)**2
        H=(1.12*ls*ls+3.4*ls)*np.sqrt((2*ls+1)/(4*math.pi))*(1+1e-9)**2
        dW=rho*sA[:R];dT=(rho*sA[R:]).reshape(R,2);ct=(cn*dT).sum(axis=1)
        V=np.zeros((len(ls),m));V[:,:R]=(1.06*G[:,None])*(counts*ct)[None,:]
        for (i,j),idx in tcol.items():
            V[:,idx]=counts[i]*(dW[i]*1.06*cn[i,j]*G+(Wr[i]+dW[i])*H*cn[i,j]*ct[i])
        expected=(V*1.0001+vr.TINY)@sA
        self.assertTrue(np.all(sb.variation_rows(rho,sA,R,Wr,counts,cn,tcol,ls,vr)>=expected))

    def test_complete_harmonic_proof_and_streamed_residual(self):
        z,w=np.polynomial.legendre.leggauss(3)
        p=[];weights=[]
        for zz,ww in zip(z,w):
            r=math.sqrt(1-zz*zz)
            for j in range(6):
                a=j*2*math.pi/6
                p.append((r*math.cos(a),r*math.sin(a),zz))
                weights.append(ww*2*math.pi/6)
        a,b={},{}
        dense=vs.prove_sphere(5,p,weights,force_trivial_group=True,debug=a)
        with patch("sphere_block_proof.memory_fits",return_value=(True,1,1)):
            block=vs.prove_sphere(5,p,weights,force_trivial_group=True,debug=b,force_blocked=True)
        self.assertTrue(dense["proved"],dense)
        self.assertTrue(block["proved"],block)
        self.assertEqual(block["equations"],36)
        self.assertEqual(block["mode"],"full-blocked")
        self.assertTrue(np.all(a["Flo"]<=b["Fhi"]))
        self.assertTrue(np.all(b["Flo"]<=a["Fhi"]))
        self.assertLess(block["dist"],1e-8)

    def test_budget_estimate_includes_all_dense_arrays(self):
        for n,N in ((88,2643),(100,3403)):
            rows=(n+1)**2;m=3*N
            need=sb.estimate_bytes(rows,m,n,N)
            self.assertGreater(need,20*rows*m+8*rows*rows)
            self.assertLess(need,4*2**30)


if __name__=="__main__":unittest.main()
