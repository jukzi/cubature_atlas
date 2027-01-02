"""The strict Hopf product must certify equal weights, not just PI existence."""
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
from hopf_lift import lift
from sphere3_hopf_proof import prove_equal_hopf_product


class EqualHopfProductTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import flint
        except ImportError:
            raise unittest.SkipTest('python-flint not installed')
        source=ROOT/'rules/literature/2d/sphere/asym/hardin_sloane_1996/CA-S2-12-84-PI-PHN.json'
        cls.base=json.loads(source.read_text())
        x,_=lift(cls.base,25)
        cls.x=[tuple(F(float(v)) for v in row) for row in x]
        cls.w=[F(1,len(x))]*len(x)

    def test_exact_equal_weights_and_arbitrary_order(self):
        rng=np.random.default_rng(42)
        order=rng.permutation(len(self.x))
        # Changing all points in one fiber by the same exact phase is valid.
        changed=self.x.copy()
        co,si=F(3,5),F(4,5)
        for i in range(26):
            a,b,c,d=changed[i]
            changed[i]=(a*co-b*si,a*si+b*co,c*co-d*si,c*si+d*co)
        result=prove_equal_hopf_product(25,[changed[i] for i in order],self.w)
        self.assertTrue(result and result['proved'],result)
        self.assertTrue(result['equal_weights_proved'])
        self.assertEqual(result['fiber_size'],26)
        self.assertLess(float(result['dist_exact']),1e-9)

    def test_rejects_missing_node_and_unequal_weight(self):
        self.assertIsNone(prove_equal_hopf_product(25,self.x[:-1],self.w[:-1]))
        weights=self.w.copy()
        weights[0]+=F(1,10**5)
        weights[1]-=F(1,10**5)
        self.assertIsNone(prove_equal_hopf_product(25,self.x,weights))

    def test_rejects_missing_duplicate_and_cross_fiber_support(self):
        # Deleting or duplicating a complete polygon cannot certify a
        # different base, even though its remaining fibers are regular.
        missing=self.x[26:]
        self.assertIsNone(prove_equal_hopf_product(25,missing,[F(1,len(missing))]*len(missing)))
        duplicate=self.x.copy()
        duplicate[26:52]=duplicate[:26]
        self.assertIsNone(prove_equal_hopf_product(25,duplicate,self.w))
        cross=self.x.copy()
        cross[0]=cross[26]
        self.assertIsNone(prove_equal_hopf_product(25,cross,self.w))

    def test_rejects_single_bad_phase_and_wrong_degree(self):
        # A phase rotation of one point preserves its exact Hopf projection,
        # but destroys the regular polygon, hence must not be certified.
        bad=self.x.copy()
        a,b,c,d=bad[0]
        co,si=F(3,5),F(4,5)
        bad[0]=(a*co-b*si,a*si+b*co,c*co-d*si,c*si+d*co)
        self.assertIsNone(prove_equal_hopf_product(25,bad,self.w))
        self.assertIsNone(prove_equal_hopf_product(26,self.x,self.w))

    def test_allocation_failure_falls_back_to_weighted_proof(self):
        from sphere3_hopf_proof import prove_hopf
        import math
        x=np.vstack((np.eye(3),-np.eye(3)))
        base=dict(nodes=np.column_stack((x,np.full(6,4*math.pi/6))).tolist())
        points,_=lift(base,6)
        Xq=[tuple(F(float(v)) for v in row) for row in points]
        Wq=[F(1,len(Xq))]*len(Xq)
        with patch('sphere3_hopf_proof.prove_equal_hopf_product',side_effect=MemoryError):
            result=prove_hopf(6,Xq,Wq)
        self.assertTrue(result and result['proved'])
        self.assertFalse(result.get('equal_weights_proved',False))

    def test_rejects_rank_deficient_base(self):
        from sphere2_equal_orbit_proof import prove
        # Rotated tetrahedron: trivial signed-permutation symmetry but a
        # three-dimensional continuous rotation kernel. Square shape alone
        # cannot certify the fixed-weight Jacobian.
        T=np.asarray([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
        Q,_=np.linalg.qr(np.asarray([[3.2,.7,1.4],[2.5,-4.2,3.8],[5.3,1.7,-.9]]))
        with self.assertRaises((ValueError,ArithmeticError)):
            prove(T@Q,2)

if __name__=='__main__':
    unittest.main()
