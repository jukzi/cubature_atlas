"""Regression tests for exact S³ product and group invariant proofs."""
from fractions import Fraction as F
import math
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sphere3_ring46 import prove_ring46,moment
from sphere3_octa_cyclic import prove_octa_cyclic,invariant_dimension,binary_octahedral
from sphere3_tetrahedral import prove_tetrahedral,invariant_dim,invariant_basis,group_twice
from verify_4d import radial_moment


def fraction_nodes(rows):
    return [tuple(F(float(v)) for v in x) for x in rows]


class StructuredS3ProofTests(unittest.TestCase):
    def setUp(self):
        try:import flint
        except ImportError:self.skipTest("python-flint not installed")

    def test_ring46(self):
        p=[];w=[]
        for j in range(8):
            a=math.pi*j/4;p.append((math.cos(a),0,0,math.sin(a)));w.append(F(1,48))
        # Deliberately different phase from the actual literature example.
        for j in range(5):
            a=.21+j*2*math.pi/5
            for k in range(3):
                b=k*2*math.pi/3
                for s in (-1,1):
                    p.append(tuple(s*v/math.sqrt(2) for v in (math.cos(a),math.cos(b),math.sin(b),math.sin(a))))
                    w.append(F(1,45))
        for s in (-1,1):
            p += [(0,s,0,0),(0,0,s,0)]
            w += [F(1,72),F(1,40)]
            for t in (-1,1):
                p.append((0,s*math.sqrt(5/8),t*math.sqrt(3/8),0));w.append(F(1,45))
        p=fraction_nodes(p)
        result=prove_ring46(7,p,w)
        self.assertTrue(result and result["proved"],result)
        self.assertLess(float(result["dist_exact"]),1e-12)
        self.assertIsNone(prove_ring46(8,p,w))
        w[0]+=F(1,100)
        self.assertIsNone(prove_ring46(7,p,w))

    def test_octahedral_cyclic(self):
        import flint
        roots=np.sqrt(np.sort(np.roots([1,-1,.2,-1/105])))
        axis=np.array([1.,0.,0.]);v=roots
        q=np.r_[np.cross(v,axis),1+np.dot(v,axis)]
        q=Rotation.from_quat(q)
        g=Rotation.from_quat(np.array([[float(v) for v in a] for a in binary_octahedral(flint.arb)]))
        p=[]
        for i in range(7):
            l=Rotation.from_rotvec([2*np.pi*i/7+.13,0,0])
            p.extend((l*q*g).as_quat())
        # Rotation can choose either quaternion sign; both are already in
        # the proper group, so require all 336 distinct raw quaternion tuples.
        p=fraction_nodes(p)
        w=[F(1,336)]*336
        result=prove_octa_cyclic(15,p,w)
        self.assertTrue(result and result["proved"],result)
        self.assertEqual(invariant_dimension(14),0)
        self.assertIsNone(prove_octa_cyclic(16,p,w))

    def test_tetrahedral_invariant_dimension_and_basis(self):
        g=group_twice('right')
        self.assertEqual(invariant_dim(16),75)
        self.assertEqual(len(invariant_basis(16,g)),75)
        self.assertEqual(invariant_dim(2),1)

    def test_tetrahedral_interval_orbit(self):
        g=group_twice('right')
        q=np.array([.1,.2,.3,.4]);q=q/np.linalg.norm(q)
        p=fraction_nodes(g@q/2)
        w=[F(1,24)]*24
        result=prove_tetrahedral(3,p,w)
        self.assertTrue(result and result["proved"],result)
        w[0]+=F(1,100)
        # Exact orbit can be close only if every weight is close. Unlike
        # exact pattern recognition, generic Krawczyk reports any distance,
        # so the standard stored-residual gate protects malformed inputs.
        self.assertIsNone(prove_tetrahedral(7,p,w))


if __name__=="__main__":unittest.main()
