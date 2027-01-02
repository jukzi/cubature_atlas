"""Conservative S³ and B⁴ stored moment acceleration and exact fallback tests."""
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import verify_4d
from sphere3_stored_residual import exact_antipodal_representatives,stored_bound


class StoredResidualTests(unittest.TestCase):
    def assert_encloses(self,n,x,w):
        for dom in ('sphere3','hyperball'):
            e=verify_4d.stored_residual(dom,n,x,w,normalized=True)
            b=stored_bound(n,x,w,surface=dom=='sphere3')
            self.assertIsNotNone(b)
            self.assertGreaterEqual(b,e)
            self.assertLess(float(b-e),1e-10)

    def test_exact_antipodal_pairs(self):
        x=[(F(1),F(0),F(0),F(0)),(F(-1),F(0),F(0),F(0)),
           (F(0),F(1),F(0),F(0)),(F(0),F(-1),F(0),F(0))]
        w=[F(1,3)]*2+[F(-1,6)]*2
        self.assertIsNotNone(exact_antipodal_representatives(x,w))
        self.assert_encloses(12,x,w)
        # One unequal weight invalidates exact odd-moment cancellation.
        w[0]+=F(1,10**14)
        self.assertIsNone(exact_antipodal_representatives(x,w))
        self.assert_encloses(12,x,w)

    def test_random_exact_signed_input(self):
        rng=random.Random(137)
        for n in (0,3,7):
            x=[tuple(F(rng.randint(-10,10),11) for _ in range(4)) for i in range(8)]
            w=[F(rng.randint(-9,9),67) for _ in range(8)]
            self.assert_encloses(n,x,w)

    def test_underflow(self):
        tiny=F(1,2**1075)
        x=[(tiny,F(1),F(1,3),F(1,2)),(F(1,3),F(1,2),F(1),tiny)]
        w=[tiny,F(1,3)]
        self.assert_encloses(7,x,w)

    def test_reject_outside_admitted_range(self):
        self.assertIsNone(stored_bound(129,[(F(0),)*4],[F(1)]))
        self.assertIsNone(stored_bound(3,[(F(3),)*4],[F(1)]))
        self.assertIsNone(stored_bound(3,[(F(1),)*4],[F(3)]))

    def test_borderline_and_fail_use_exact_gate(self):
        x=[(F(1),F(0),F(0),F(0))]
        for dom in ('sphere3','hyperball'):
            w=[verify_4d.radial_volume_scale(dom=='sphere3')[2]]
            # Force an upper bound just above the normalized tolerance.
            with patch("sphere3_stored_residual.stored_bound",return_value=F(1001,10**14)):
                with patch.object(verify_4d,"stored_residual",wraps=verify_4d.stored_residual) as exact:
                    stored,proof=verify_4d.radial_check(dom,13,x,w)
            self.assertTrue(exact.called)
            self.assertFalse(stored["res_ok"])
            self.assertFalse(proof["proved"])


if __name__=="__main__":unittest.main()
