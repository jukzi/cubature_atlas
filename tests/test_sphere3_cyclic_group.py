"""Tests for coupled polyhedral-cyclic invariant interval proofs."""
from fractions import Fraction as F
import math
import unittest
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sphere3_cyclic_group import product_invariant_dim,mod_product,invariant_basis,prove_cyclic_product
from sphere3_icosahedral import group_quadratic


class CyclicGroupTests(unittest.TestCase):
    def setUp(self):
        try:import flint
        except ImportError:self.skipTest("python-flint not installed")

    def test_exact_cyclic_invariant_dimensions(self):
        d,g=group_quadratic('ico','right',True)
        D=product_invariant_dim(18,3,d,g)
        self.assertEqual(D,6)
        self.assertEqual(len(invariant_basis(18,mod_product(3,d,g),D)),D)
        D=product_invariant_dim(28,7,d,g)
        self.assertEqual(D,8)
        self.assertEqual(len(invariant_basis(28,mod_product(7,d,g),D)),D)
        d,g=group_quadratic('octa','right')
        D=product_invariant_dim(22,2,d,g)
        self.assertEqual(D,42)
        self.assertEqual(len(invariant_basis(22,mod_product(2,d,g),D)),D)

    def test_octahedral_cyclic_interval_certificate(self):
        # Independent exact degree-15 Hopf rule, different phase from
        # published quadratures. This tests the generic invariant solver,
        # not the closed-form witness path.
        roots=np.sqrt(np.sort(np.roots([1,-1,.2,-1/105])))
        axis=np.array([1.,0.,0.]);v=roots
        q=Rotation.from_quat(np.r_[np.cross(v,axis),1+np.dot(v,axis)]).as_quat()
        d,g=group_quadratic('octa','right')
        right=(g[:,:,:,0]+math.sqrt(d)*g[:,:,:,1])/4
        p=[]
        from sphere3_cyclic_group import cyclic_matrix
        for i in range(7):
            a=math.pi*i/7+.071
            p.extend(np.array(cyclic_matrix(math.cos(a),math.sin(a)))@right@q)
        p=[tuple(F(float(v)) for v in x) for x in p];w=[F(1,336)]*336
        result=prove_cyclic_product(15,p,w)
        self.assertTrue(result and result['proved'],result)
        self.assertEqual(result['cyclic'],7)
        self.assertLess(float(result['dist_exact']),1e-8)
        # Force the high-precision inverse path used when the monomial
        # Jacobian loses numerical rank in binary64.
        from unittest.mock import patch
        with patch("sphere3_cyclic_group.approximate_inverse",return_value=(None,"test")):
            high=prove_cyclic_product(15,p,w)
        self.assertTrue(high and high['proved'],high)
        self.assertLess(float(high['dist_exact']),1e-8)
        self.assertIsNone(prove_cyclic_product(19,p,w))


if __name__=="__main__":unittest.main()
