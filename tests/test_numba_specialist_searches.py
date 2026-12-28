"""Optimized family-search kernels: reference parity and actual nopython use."""
import itertools
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import sphere_grid_search as sg
import sphere_free_search as sf
import sphere_orbit_search as so
import sphere_full_harmonic_search as sfull
import sphere_harmonic_kernels as sh
import ball_harmonic_search as bh
import ball_lambert_pair_search as bp
import ball_central_search as bc
import ball_symmetric_search as bs
import disk_search as ds
import disk_lambert_search as dl
import disk_equal_search as de
import disk_ring_fixed_search as dr
import disk_moment_kernels as dk
import equal_weights_search3d as e3
import equal_weights_square as es
import equal_weights_triangle_sym as et
import theoretical_weights as tw
import tensor_moment_kernels as tk
import simplex_fixed_kernels as sk


class SpecialistNumbaTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)

    def compiled(self,dispatcher):
        if os.environ.get("CUBATURE_TEST_REQUIRE_NUMBA")=="1":
            self.assertIsNotNone(dispatcher)
            self.assertTrue(dispatcher.nopython_signatures)

    def same(self,a,b,atol=2e-11):
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=atol)

    def test_sphere_harmonic_production_paths(self):
        theta=self.rng.uniform(.05,math.pi-.05,18)
        phi=self.rng.uniform(-math.pi,math.pi,18)
        for central in (True,False):
            a=sg.real_rows(17,central,theta,phi,True)
            self.compiled(sh.real_rows_fast)
            with patch.object(sg,"real_rows_fast",None):
                b=sg.real_rows(17,central,theta,phi,True)
            for x,y in zip(a,b):
                self.same(x,y)
            rule=sf.Rule(17,central)
            a=rule.rows(theta,phi,True)
            self.compiled(sh.real_rows_fast)
            with patch.object(sf,"real_rows_fast",None):
                b=rule.rows(theta,phi,True)
            for x,y in zip(a,b):
                self.same(x,y)
        # The public SciPy-backed row evaluator also accepts nonphysical
        # angle extensions; do not silently change its sign convention.
        extended=np.array([-2.4,-.01,0.,math.pi,3.8,6.7])
        azimuth=phi[:len(extended)]
        a=sg.real_rows(8,False,extended,azimuth,True)
        with patch.object(sg,"real_rows_fast",None):
            b=sg.real_rows(8,False,extended,azimuth,True)
        for x,y in zip(a,b):
            self.same(x,y)
        X=np.c_[np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)]
        problem=so.Problem(9,["a1","d"])
        a=problem.harmonics(X)
        self.compiled(sh.real_rows_fast)
        with patch.object(so,"real_rows_fast",None):
            b=problem.harmonics(X)
        self.same(a,b)
        F,G=sfull.basis(17,X,True)
        self.compiled(sh.octahedral_fast)
        with patch.object(sfull,"octahedral_fast",None):
            f,g=sfull.basis(17,X,True)
        self.same(F,f)
        # Old and new Cartesian extensions differ off S², but their
        # derivatives along the tangent plane must be identical.
        tangent=lambda A:A-X[None,:,:]*(A*X[None,:,:]).sum(axis=2)[:,:,None]
        self.same(tangent(G),tangent(g))

    def test_ball_harmonic_paths(self):
        X=self.rng.normal(size=(12,3))
        X*=self.rng.uniform(.15,.95,(12,1))/np.linalg.norm(X,axis=1)[:,None]
        system=bh.HarmonicSystem(11)
        F,G=system.averaged(X)
        self.compiled(sh.octahedral_fast)
        with patch.object(bh,"octahedral_fast",None):
            f,g=system.averaged(X)
        self.same(F,f)
        self.same(G,g)
        W=np.full(len(X),1/(2*len(X)))
        paired=bp.CentralHarmonicSystem(9)
        r,J=paired.residual_jac(X,W,True)
        self.compiled(sh.real_rows_fast)
        self.same(r,paired.residual_jac(X,W,False))
        with patch.object(bp,"real_rows_fast",None):
            rr,JJ=paired.residual_jac(X,W,True)
        self.same(r,rr)
        self.same(J,JJ)

    def test_ball_legendre_and_mapped_paths(self):
        X=self.rng.uniform(-.45,.45,(14,3))
        W=np.full(len(X),1/(2*len(X)))
        sysm=bc.System(8)
        r,J=sysm.residual_jac(X,W)
        self.compiled(tk.ball_pair_fast)
        with patch.object(bc,"ball_pair_fast",None):
            rr,JJ=sysm.residual_jac(X,W)
        self.same(r,rr)
        self.same(J,JJ)
        E=np.asarray(bs.invariant_exponents(15),float)
        a,b=bs.orbit_sums([.1,.2,.3],"abc",E)
        self.compiled(bs._orbit_fast)
        with patch.object(bs,"_orbit_fast",None):
            aa,bb=bs.orbit_sums([.1,.2,.3],"abc",E)
        self.same(a,aa)
        self.same(b,bb)
        perm=np.array(list(itertools.permutations(range(3))))
        v=bs.mapped_values(X,perm,E.astype(int))
        self.compiled(bs._mapped_values_fast)
        with patch.object(bs,"_mapped_values_fast",None):
            vv=bs.mapped_values(X,perm,E.astype(int))
        self.same(v,vv)

    def test_disk_native_orbit_ring_and_equal_paths(self):
        P=ds.Problem(23,2,(1,3,4,5))
        u=P.start()
        r,J=dl.residual_jacobian(P,u)
        self.compiled(dk.orbit_rows_fast)
        self.same(r,P.residual(u))
        with patch.object(dl,"orbit_rows_fast",None),patch.object(ds,"orbit_rows_fast",None):
            rr,JJ=dl.residual_jacobian(P,u)
            rr2=P.residual(u)
        self.same(r,rr)
        self.same(r,rr2)
        self.same(J,JJ)
        kind=[0,1,1]
        z=np.array([.01,.2,.3,.2,.5,.2,.9])
        r,J=ds.ring_residual_jac(17,2,1,kind,z)
        self.compiled(dk.ring_rows_fast)
        with patch.object(ds,"ring_rows_fast",None):
            rr,JJ=ds.ring_residual_jac(17,2,1,kind,z)
        self.same(r,rr)
        self.same(J,JJ)
        # One small, bounded fit exercises the actual legacy EQW backend.
        X,err=de.fit(3,2,4)
        self.compiled(dk.equal_rows_fast)
        self.assertLess(err,1e-12)
        radius=self.rng.uniform(.1,.99,30)
        angle=self.rng.uniform(0,2*math.pi,30)
        for mode in ("TW","EQW"):
            a=dr.values(radius,angle,12,mode,21)
            self.compiled(dk.fixed_ring_fast)
            with patch.object(dr,"fixed_ring_fast",None):
                b=dr.values(radius,angle,12,mode,21)
            for x,y in zip(a,b):
                self.same(x,y)

    def test_equal_weight_box_and_simplex_paths(self):
        prob=e3.CubeProblem(5,12)
        x=prob.start()
        r,J=prob.resid_jac(x)
        self.compiled(tk.tensor_rows_fast)
        with patch.object(e3,"tensor_rows_fast",None):
            rr,JJ=prob.resid_jac(x)
        self.same(r,rr)
        self.same(J,JJ)
        prob=e3.TetraProblem(3,12)
        x=prob.start()
        r,J=prob.resid_jac(x)
        self.compiled(sk.tetra_raw_fast)
        with patch.object(e3,"tetra_raw_fast",None):
            rr,JJ=prob.resid_jac(x)
        self.same(r,rr)
        self.same(J,JJ)
        kinds,par,cent=es.lattice_orbits(5,"d4")
        x=par.T.ravel()
        prob=es.Sys(kinds,cent,6,"d4")
        r,J=prob.rj(x)
        self.compiled(tk.square_orbits_fast)
        with patch.object(es,"square_orbits_fast",None):
            rr,JJ=es.Sys(kinds,cent,6,"d4").rj(x)
        self.same(r,rr)
        self.same(J,JJ)
        par=self.rng.uniform(.1,1.3,(5,2))
        par[0,1]=et.MIRROR_B
        N=et.count_nodes(par,True)
        x=par.T.ravel()
        r=et._residual(x,9,True)
        A,B=et._jac_block(par,9,N)
        self.compiled(sk.dubiner_blocks_fast)
        with patch.object(et,"dubiner_blocks_fast",None):
            rr=et._residual(x,9,True)
            AA,BB=et._jac_block(par,9,N)
        self.same(r,rr)
        self.same(A,AA)
        self.same(B,BB)

    def test_theoretical_weight_tensor_paths(self):
        p=self.rng.uniform(.2,2.7,30)
        idx=tw.box_basis_idx(3,5)
        r,J=tw.box_resid_jac(p,3,5,idx)
        self.compiled(tk.tensor_rows_fast)
        self.compiled(tk.density_tensor_fast)
        with patch.object(tw,"tensor_rows_fast",None),patch.object(tw,"tensor_axis_fast",None),patch.object(tw,"density_tensor_fast",None):
            rr,JJ=tw.box_resid_jac(p,3,5,idx)
        self.same(r,rr)
        self.same(J,JJ)
        r,J=tw.tetra_resid_jac(p,3,raw=True)
        self.compiled(tk.tensor_axis_fast)
        with patch.object(tw,"tensor_rows_fast",None),patch.object(tw,"tensor_axis_fast",None):
            rr,JJ=tw.tetra_resid_jac(p,3,raw=True)
        self.same(r,rr)
        self.same(J,JJ)


if __name__=="__main__":
    unittest.main()
