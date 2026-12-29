import os,sys,unittest,math,itertools
from pathlib import Path
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
try:
    from verify_equal4d import certify
except ImportError:
    certify=None
@unittest.skipIf(certify is None,'python-flint not installed')
class EqualWeightProofTests(unittest.TestCase):
    def test_degree_two_box(self):
        X=[[Fraction(str(v/math.sqrt(3))) for v in x] for x in itertools.product((-1,1),repeat=4)]
        r=certify('tesseract',2,X,[Fraction(1)]*16)
        self.assertTrue(r['proved'])
        self.assertEqual(r['equations'],10)
        self.assertEqual(r['exact_weight'],'1')
        self.assertGreater(r['margin'],0)
        self.assertLess(r['dist'],1e-12)
