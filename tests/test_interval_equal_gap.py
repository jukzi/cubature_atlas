"""Small deterministic regressions for ordered equal-weight interval fitting."""
import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legvander

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code"))
from interval_equal_gap import gap_fit, lower_bound, moments


class IntervalEqualGapTests(unittest.TestCase):
    def test_derivative(self):
        y=np.array([.15,.42,.71,.93])
        r,j=moments(y,9,1)
        eps=1e-6
        for i in range(len(y)):
            d=np.zeros_like(y)
            d[i]=eps
            numeric=(moments(y+d,9,1)[0]-moments(y-d,9,1)[0])/(2*eps)
            np.testing.assert_allclose(j[:,i],numeric,rtol=2e-8,atol=2e-9)

    def test_fit(self):
        y,res=gap_fit(9,9,71,steps=250)
        self.assertIsNotNone(y)
        x=np.r_[-y[::-1],0.,y]
        self.assertLess(res,1e-14)
        self.assertGreater(min(np.diff(np.r_[-1,x,1])),1e-6)
        np.testing.assert_allclose(legvander(x,9).mean(0)[1:],0,atol=1e-14)
        self.assertEqual(lower_bound(101),716)


if __name__=="__main__":
    unittest.main()
