"""Small checks for prism fixed-weight starts; no nonlinear solve in PR CI."""
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from prism_fixed_product_search import layouts, start, SIZES, weights, products, valid
from prism_fixed_orbit_refit import expand

class PrismFixedProductTest(unittest.TestCase):
    def test_layout_sizes(self):
        for n in range(2,20):
            patterns=list(layouts(n))
            self.assertTrue(patterns)
            for p in patterns:
                self.assertEqual(sum(a*b for a,b in zip(p,SIZES)),n)
        p=(1,1,1,1,1,1)
        X,W=expand(start(p,np.random.default_rng(42)))
        self.assertEqual(len(X),sum(SIZES))
        self.assertTrue(np.all(X[:,:2]>0))
        self.assertTrue(np.all(X[:,:2].sum(axis=1)<1))
        self.assertTrue(np.all(np.abs(X[:,2])<1))
        self.assertAlmostEqual(weights(X,'TW').sum(),1)
        np.testing.assert_array_equal(weights(X,'EQW'),np.full(len(X),1/len(X)))

    def test_degree_three_product(self):
        for mode in ('EQW','TW'):
            X,paths=products(3,mode)
            self.assertEqual(len(paths),2)
            self.assertTrue(valid(3,X,mode))

if __name__=='__main__':
    unittest.main()
