"""Independent fixed-normalized-node square interpolation certificate."""
from fractions import Fraction
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,os.path.join(os.path.dirname(os.path.dirname(__file__)),"tools"))
import verify_rigorous as vr
import verify_sphere as sphere
from sphere_fixed_interpolation_proof import prove,primitive,setup_rows,values


class FixedSphereInterpolationTests(unittest.TestCase):
    def setUp(self):
        a = Fraction("0.57735026918962576450914878050195746")
        self.X = [(a,a,a),(a,-a,-a),(-a,a,-a),(-a,-a,a)]
        self.W = [Fraction("3.14159265358979323846264338327950288")]*4
        sphere.bind(vr)

    def test_exact_rank_positive_weights_and_actual_residual(self):
        out = prove(1,self.X,self.W,vr)
        self.assertIsNotNone(out)
        self.assertTrue(out["proved"])
        self.assertEqual(out["equations"],4)
        self.assertEqual(out["quality_proved"],"PI")
        self.assertGreater(out["rank_sigma_min_lower"],0)
        self.assertLess(out["inverse_contraction"],1)
        self.assertLess(out["res_bound"],1e-28)
        self.assertLess(out["dist"],1e-28)

    def test_degree_one_harmonic_scaling(self):
        from flint import arb
        rows,c = setup_rows(1)
        h = values(1,primitive((Fraction(1),Fraction(0),Fraction(0))),rows,c)
        self.assertEqual(h[0],1)
        self.assertEqual(h[1],0)
        self.assertTrue(h[2].overlaps(-arb(3).sqrt()))
        self.assertEqual(h[3],0)

    def test_reject_wrong_count_or_duplicate_normalized_direction(self):
        self.assertIsNone(prove(2,self.X,self.W,vr))
        duplicate = list(self.X)
        duplicate[1] = tuple(x*Fraction("1.00000000000001") for x in duplicate[0])
        self.assertIsNone(prove(1,duplicate,self.W,vr))

    def test_reject_rank_deficient_distinct_equator(self):
        X = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)]
        self.assertIsNone(prove(1,X,self.W,vr))

    def test_reject_negative_and_wrong_weight(self):
        self.assertIsNone(prove(1,self.X,[-w for w in self.W],vr))
        self.assertIsNone(prove(1,self.X,[2*self.W[0]]+self.W[1:],vr))

    def test_allocation_failure_fallback(self):
        # If live RAM changes after the guard, an allocation failure does
        # not become a certificate or propagate into the normal verifier.
        with patch("sphere_fixed_interpolation_proof._prove",side_effect=MemoryError):
            self.assertIsNone(prove(1,self.X,self.W,vr))
            with patch.object(sphere,"prove_sphere",return_value={"proved":True,"weights_proved":"P","pos":True,"res_bound":1e-15}) as old:
                st,ex = sphere.check(1,self.X,self.W)
                old.assert_called_once()
                self.assertTrue(st["res_ok"])
                self.assertTrue(ex["proved"])

    def test_no_memory_fallback_and_existing_dispatch(self):
        with patch("sphere_fixed_interpolation_proof.memory_fits",return_value=False):
            self.assertIsNone(prove(1,self.X,self.W,vr))
            with patch.object(sphere,"prove_sphere",return_value={"proved":True,"weights_proved":"P","pos":True,"res_bound":1e-15}) as old:
                st,ex = sphere.check(1,self.X,self.W)
                old.assert_called_once()
                self.assertTrue(st["res_ok"])
                self.assertTrue(ex["proved"])
        st,ex = sphere.check(1,self.X,self.W)
        self.assertTrue(st["res_ok"])
        self.assertEqual(ex["mode"],"fixed-normalized-sphere-weight-inverse")


if __name__=="__main__":
    unittest.main()
