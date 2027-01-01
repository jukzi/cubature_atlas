"""Unrestricted symmetric reduction retains real masses and ambient identities."""
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import quality_reduce_sym as search


class QualityReduceSymTest(unittest.TestCase):
    def rule(self,domain,radius,axis_mass,center_mass):
        d=search.atlas.DIM[domain]
        X=np.vstack([np.zeros((1,d)),radius*np.eye(d),-radius*np.eye(d)])
        W=np.r_[center_mass,np.full(2*d,axis_mass/(2*d))]*search.atlas.VOL[domain]
        return dict(domain=domain,nodes=X.tolist(),weights=W.tolist())

    def test_signed_weight_orbit_fit(self):
        # q3 cube formula with radius .8 and negative centroid mass. This
        # exact sign is not encoded by the optimizer's parameterization.
        src=self.rule('cube',.8,1/.8**2,1-1/.8**2)
        group,frame=search.affine_group('cube',src)
        orbits=search.reconstruct(src,group,frame)
        basis=search.make_basis('cube',3,group)
        start=search.pack(orbits)
        start[0]+=.01
        u,res=search.lm(basis,orbits,start,time.monotonic()+3,25)
        rec,stock=search.candidate('cube',3,group,frame,orbits,u)
        self.assertEqual(rec['quality'],'NI')
        self.assertEqual(rec['symmetry'],'full')
        self.assertLess(stock,1e-12)
        self.assertLess(res,1e-12)

    def test_surface_keeps_ambient_coordinates_and_moments(self):
        # For p3, a shell of radius 2 with mass 1/4 and the origin of
        # mass 3/4 integrates S2 exactly, despite all nodes being exterior
        # to the surface. The p5 radial fourth moment must reject it.
        src=self.rule('sphere',2.,.25,.75)
        group,frame=search.affine_group('sphere',src)
        orbits=search.reconstruct(src,group,frame)
        u=search.pack(orbits)
        rec,stock=search.candidate('sphere',3,group,frame,orbits,u)
        self.assertEqual(rec['quality'],'PO')
        self.assertGreater(max(np.linalg.norm(rec['nodes'],axis=1)),1.9)
        self.assertLess(stock,1e-12)
        self.assertIsNone(search.candidate('sphere',5,group,frame,orbits,u))
        basis=search.make_basis('sphere',5,group)
        r,_=search.system(basis,orbits,u)
        self.assertGreater(np.linalg.norm(r),.1)

    def test_full_group_orbits(self):
        # Every generic 4-simplex node expands to S5's 120 images.
        src=dict(domain='pentatope',nodes=[[.1,.12,.17,.23]],weights=[1.])
        group,_=search.affine_group('pentatope',src)
        self.assertEqual(len(group),120)
        self.assertEqual(len(search.unique_images(group,np.asarray(src['nodes'][0]))),120)
