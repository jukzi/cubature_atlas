"""Complete harmonic charts and certified underdetermined fixed-EQW bases."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
sys.path.insert(0,str(ROOT/'code'))


class EqualHarmonicSubsystemTests(unittest.TestCase):
    def setUp(self):
        try:
            import flint
        except ImportError:
            self.skipTest('python-flint not installed')

    def test_exact_value_and_box_derivatives(self):
        import flint
        from sphere2_equal_harmonics import jets,setup_rows
        from sphere_fixed_interpolation_proof import values
        A=flint.arb
        with flint.ctx.workprec(160):
            rows,coeff=setup_rows(5)
            q=[A(3),A(4),A(5)]
            axes=(0,2)
            val,dv=jets(5,q,axes,rows,coeff)
            ref=values(5,(3,4,5),rows,coeff)
            for a,b in zip(val,ref):
                self.assertTrue(a.overlaps(b))
            # Exact whole-box enclosure of a shifted derivative.
            rad=A(1)/10**6
            box=[q[0]+A(0,rad),q[1],q[2]+A(0,rad)]
            _,wide=jets(5,box,axes,rows,coeff)
            _,point=jets(5,[q[0]+rad/2,q[1],q[2]-rad/3],axes,rows,coeff)
            for u,v in zip(wide,point):
                self.assertTrue(all(a.contains(b) for a,b in zip(u,v)))
            # Center derivative versus the symmetric difference; independent
            # formula check, not invoked by the verifier.
            step=A(1)/10**8
            for j,k in enumerate(axes):
                plus=q.copy()
                minus=q.copy()
                plus[k]+=step
                minus[k]-=step
                a,_=jets(5,plus,axes,rows,coeff)
                b,_=jets(5,minus,axes,rows,coeff)
                self.assertLess(max(abs(float((x-y)/(2*step)-d[j])) for x,y,d in zip(a,b,dv)),1e-10)

    @staticmethod
    def two_tetrahedra():
        T=np.asarray([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
        q1,_=np.linalg.qr(np.asarray([[3.2,.7,1.4],[2.5,-4.2,3.8],[5.3,1.7,-.9]]))
        q2,_=np.linalg.qr(np.asarray([[.2,2.7,-1.4],[-3.5,.2,1.8],[2.3,-1.7,1.9]]))
        return np.vstack((T@q1,T@q2))

    def test_underdetermined_exact_equal_weights_and_frozen_variables(self):
        from sphere2_equal_orbit_proof import prove
        X=self.two_tetrahedra()
        stats,boxes=prove(X,2)
        self.assertEqual(stats['equations'],8)
        self.assertEqual(stats['coordinate_variables'],16)
        self.assertEqual(len(set(stats['selected_coordinates'])),8)
        self.assertEqual(stats['basis_kind'],'real-harmonics')
        self.assertEqual(stats['normalized_equal_weight'],'1/8')
        self.assertEqual(len(boxes),8)
        self.assertLess(stats['distance_upper'],1e-10)

    def test_central_uses_complete_even_harmonics(self):
        from sphere2_equal_orbit_proof import prove
        # Two generic rotations of an octahedron give a positive 3-design.
        X0=np.vstack((np.eye(3),-np.eye(3)))
        q1,_=np.linalg.qr(np.asarray([[3.2,.7,1.4],[2.5,-4.2,3.8],[5.3,1.7,-.9]]))
        q2,_=np.linalg.qr(np.asarray([[.2,2.7,-1.4],[-3.5,.2,1.8],[2.3,-1.7,1.9]]))
        X=np.vstack((X0@q1,X0@q2))
        stats,boxes=prove(X,3)
        self.assertEqual(stats['group'],2)
        self.assertEqual(stats['equations'],5)
        self.assertEqual(stats['coordinate_variables'],12)
        self.assertEqual(stats['basis_kind'],'even-real-harmonics')
        self.assertEqual(len(boxes),12)

    def test_bad_proposal_and_bad_base_rejected(self):
        from sphere2_equal_orbit_proof import prove
        X=self.two_tetrahedra()
        # A floating QR proposal cannot certify invalid repeated columns.
        with patch('sphere2_equal_orbit_proof.qr',return_value=(None,None,np.zeros(16,dtype=int))):
            with self.assertRaises(ValueError):
                prove(X,2)
        bad=X.copy()
        bad[0]=[0,0,1]
        with self.assertRaises((ValueError,ArithmeticError)):
            prove(bad,2)
        with self.assertRaises((ValueError,ArithmeticError)):
            prove(X[:3],3)

    def test_womersley_146_fixed_weight_base(self):
        from sphere2_equal_orbit_proof import prove
        src=ROOT/'rules/literature/2d/sphere/asym/womersley_2018/CA-S2-16-146-PI-WOM.json'
        d=json.loads(src.read_text())
        X=np.array([v[:3] for v in d['nodes']])
        self.assertEqual(len(set(v[3] for v in d['nodes'])),1)
        stats,_=prove(X,16)
        self.assertEqual(stats['coordinate_variables'],292)
        self.assertEqual(stats['equations'],288)
        self.assertEqual(len(set(stats['selected_coordinates'])),288)
        self.assertEqual(stats['normalized_equal_weight'],'1/146')
        self.assertLess(stats['distance_upper'],1e-10)

if __name__=='__main__':
    unittest.main()
