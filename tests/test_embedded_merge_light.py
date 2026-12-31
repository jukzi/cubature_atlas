"""Light-node compaction preserves embedded indices and pair checks."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from embedded_merge_light import merge_light


class EmbeddedMergeLightTests(unittest.TestCase):
    def rule(self):
        a = 1/math.sqrt(3)
        tiny = 1e-14
        return {'domain':'square', 'degree':3,
                'nodes':[[a,-a], [a,a], [a+1e-5,-a], [-a,-a], [-a,a]],
                'weights':[1-tiny,1,tiny,1,1],
                'embedding':{'degree':1,'points':2,
                             'status':'found','quality':'PI',
                             'weights':[[1,2.0],[3,2.0]]}}

    def test_merge_and_central_snap(self):
        r = self.rule()
        x, wh, wl = merge_light(r, central=True)
        self.assertEqual(len(wh),4)
        np.testing.assert_array_equal(x[0],-x[1])
        np.testing.assert_allclose(wh,1,rtol=0,atol=1e-15)
        np.testing.assert_array_equal(wl,[2,2])
        self.assertEqual(len(r['nodes']),5)

    def test_reject_incompatible_support(self):
        r = self.rule()
        r['embedding']['weights'] = [[0,2.0],[1,2.0]]
        with self.assertRaises(ValueError):
            merge_light(r, central=True)


if __name__ == '__main__':
    unittest.main()
