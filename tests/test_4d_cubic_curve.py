"""Original 8-node Slobodkins--Tausch cubic pentatope witness, no refit."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import verify_4d as V
from verify_pentatope_cubic import prove_cubic8

# Author archive gen-quad, pin 994f84ff4a39a5dbd5815345f7adf00e3fff2acf.
# Original transformed source values in #2530, parsed without rounding.
ROWS=json.loads("""[
  [
   0.18479755218336036,
   0.1853314312733061,
   0.06091658689576574,
   0.06151962221001754,
   0.00516059514190643
  ],
  [
   0.04812780178186466,
   0.04635266385960895,
   0.22098764271625593,
   0.22063141684456822,
   0.004498000381957911
  ],
  [
   0.37207047477986943,
   0.38400680413668953,
   0.09658422129748373,
   0.09672339548390999,
   0.0046959389301167425
  ],
  [
   0.530630441984404,
   0.04324548014866731,
   0.14219710981096906,
   0.14219876517528401,
   0.005870795759092562
  ],
  [
   0.14306831444133594,
   0.1430700838837643,
   0.5348348498472335,
   0.03566071406959167,
   0.005564855189432314
  ],
  [
   0.03862368916777048,
   0.5302520875875342,
   0.1435445116315313,
   0.14354277931058118,
   0.005720017732432255
  ],
  [
   0.10625681324363379,
   0.10590236086365623,
   0.3810545290698547,
   0.3766486083844538,
   0.0045379433066459795
  ],
  [
   0.14264893090043707,
   0.1426471887836951,
   0.03738381208416374,
   0.5349636740966482,
   0.005618520225082474
  ]
 ]""",parse_float=F)
X=[p[:4] for p in ROWS]
W=[p[4] for p in ROWS]


class CubicCurveTests(unittest.TestCase):
    def test_published_rule_exact_witness(self):
        st,ex=V.check("pentatope",3,X,W)
        self.assertTrue(st["res_ok"],st)
        self.assertLess(st["res_bound"],3e-15)
        self.assertTrue(ex["proved"],ex)
        self.assertEqual(ex["mode"],"exact-cubic-simplex-curve")
        self.assertEqual(ex["quality_proved"],"PI")
        self.assertLess(ex["dist"],1e-12)

    def test_bad_rule_cannot_match_witness(self):
        bad=W[:];bad[0]+=F(1,10**6)
        self.assertIsNone(prove_cubic8(X,bad))
        self.assertIsNone(prove_cubic8(X[:-1]+[X[0]],W))
        self.assertIsNone(prove_cubic8(X,[-w for w in W]))


if __name__=="__main__":
    unittest.main()
