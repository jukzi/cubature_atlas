"""Tests for quadratic quaternion-group certificates."""
from fractions import Fraction as F
import math
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sphere3_icosahedral import group_quadratic, group_valid, invariant_dim, invariant_basis, prove_quadratic_group


class QuadraticGroupTests(unittest.TestCase):
    def setUp(self):
        try:import flint
        except ImportError:self.skipTest("python-flint not installed")

    def test_group_closure_and_exact_invariant_dimensions(self):
        d,g=group_quadratic('ico','right',True)
        self.assertTrue(group_valid(d,g))
        self.assertEqual(len(g),120)
        self.assertEqual(invariant_dim(18,d,g),14)
        self.assertEqual(len(invariant_basis(18,d,g,14)),14)
        d,g=group_quadratic('octa','right')
        self.assertTrue(group_valid(d,g))
        self.assertEqual(len(g),48)
        self.assertEqual(invariant_dim(22,d,g),80)
        self.assertEqual(len(invariant_basis(22,d,g,80)),80)
        g[0,0,0,0]+=1
        self.assertFalse(group_valid(d,g))

    def test_rotated_binary_icosahedral_group(self):
        # A non-template 120-node degree-11 rule: arbitrary left translate
        # of the binary icosahedral group keeps every low harmonic exact.
        d,g=group_quadratic('ico','right',True)
        G=(g[:,:,:,0]+math.sqrt(d)*g[:,:,:,1])/4
        q=np.array([.1,.2,.3,.4]);q=q/np.linalg.norm(q)
        p=[tuple(F(float(v)) for v in x) for x in G@q]
        w=[F(1,120)]*120
        result=prove_quadratic_group(11,p,w)
        self.assertTrue(result and result['proved'],result)
        self.assertEqual(result['mode'],'ico-sphere3-krawczyk')
        self.assertLess(float(result['dist_exact']),1e-8)
        self.assertIsNone(prove_quadratic_group(15,p,w))


if __name__=="__main__":unittest.main()
