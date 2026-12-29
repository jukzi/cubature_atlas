"""D2 Lambert ring construction and dense-workspace handling."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import disk_lambert_search as d


class LambertRingTests(unittest.TestCase):
    def test_exact_folding_for_both_phases(self):
        # Counts112 and142 used to duplicate folded angles in a decimal bin.
        for count in (2,4,6,14,112,142,194,336,496):
            for offset in (0,1):
                o,layers=d.start(121,[count],offset)
                self.assertEqual(d.orbit_count(o),count+1)
                P,u=d.pack(121,o)
                X,W=map(np.asarray,P.nodes(u))
                phase=layers[0]['phase'];r=layers[0]['r']
                theta=(2*np.arange(count)+phase)*math.pi/count
                expected=np.vstack((np.zeros((1,2)),np.column_stack((r*np.cos(theta),r*np.sin(theta)))))
                distance,idx=cKDTree(X).query(expected)
                self.assertLess(float(distance.max()),2e-14)
                self.assertEqual(len(set(idx)),count+1)
                self.assertAlmostEqual(float(W.sum()),math.pi,places=12)
                for sign in ((-1,1),(1,-1),(-1,-1)):
                    dist,indices=cKDTree(X).query(X*np.array(sign))
                    self.assertLess(float(dist.max()),2e-14)
                    np.testing.assert_array_equal(W,W[indices])

    def test_degree_121_config_regression(self):
        # This is the exact target in the reported Windows traceback.
        for target in (2521,2520):
            candidate=d.config(121,'uniform',target,set())
            self.assertIsNotNone(candidate)
            _,counts,offset,slack,o,layers=candidate
            self.assertEqual(d.orbit_count(o),1+sum(counts))
            self.assertGreaterEqual(slack,1)
            self.assertTrue(all(c%2==0 for c in counts))
            self.assertLessEqual(abs(d.orbit_count(o)-target),4)

    def test_invalid_layout(self):
        for counts,offset in (([5],0),([0],1),([4],2)):
            with self.assertRaises(ValueError):d.start(9,counts,offset)

    def test_preflight_at_impossible_degree(self):
        with tempfile.TemporaryDirectory() as out, patch('search_memory.available_ram_bytes',return_value=128*2**20), \
             patch.object(d,'config') as config, \
             patch.object(d,'grid') as grid, redirect_stdout(StringIO()) as log:
            d.main(['--degree','151','--target','4001','--out',out,'--seconds','1'])
        config.assert_not_called();grid.assert_not_called()
        self.assertIn('no admissible dense D2 fit',log.getvalue())
        self.assertIn('8,561,476',log.getvalue())

    def test_overbudget_layout_is_not_fit(self):
        o,_=d.start(9,[6,14],0)
        with patch.object(d,'memory_limit',return_value=1), patch.object(d,'least_squares') as ls, redirect_stdout(StringIO()) as log:
            self.assertIsNone(d.fit(9,o,float('inf'),10))
        ls.assert_not_called()
        self.assertIn('dense Jacobian entries',log.getvalue())

if __name__=='__main__':unittest.main()
