"""Fixed-node Gaussian interpolation: exact linear existence, no false proof."""
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'code')]
from flint import ctx
from gaussian_interpolatory_proof import prove_interpolatory, MODE
from gauss_weight_proof import check


class GaussianInterpolationProofTest(unittest.TestCase):
    def test_linear_hermite_witness(self):
        x=[(F(1),F(0)),(F(0),F(1)),(F(-1),F(-1))]
        w=[F('1.0471975511966'),F('1.0471975511965'),F('1.0471975511965')]
        prev=ctx.prec
        result=prove_interpolatory(1,2,x,w)
        self.assertEqual(ctx.prec,prev)
        self.assertTrue(result['proved'])
        self.assertEqual(result['mode'],MODE)
        self.assertLess(result['dist'],1e-12)
        self.assertLess(result['relative_weight_bound'],1e-10)
        s,e=check('plane_gauss',1,x,w)
        self.assertTrue(s['res_ok'])
        self.assertEqual(e['quality_proved'],'PI')
        self.assertEqual(e['mode'],MODE)

    def test_reject_singular_or_wrong_weights(self):
        x=[(F(-1),F(0)),(F(0),F(0)),(F(1),F(0))]
        self.assertIsNone(prove_interpolatory(1,2,x,[F(1)]*3))
        self.assertIsNone(prove_interpolatory(1,2,[(F(0),F(0))]*3,[F(1)]*3))
        self.assertIsNone(prove_interpolatory(1,1,[(F(-1),),(F(1),)],[F(1),F(-1)]))
        self.assertIsNone(prove_interpolatory(1,1,[(F(-1),),(F(1),)],[F(1),F(1)]))

if __name__=='__main__':unittest.main()
