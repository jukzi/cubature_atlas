"""Regression tests for fixed-equal-mass cyclic-antipodal sphere designs."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"code"),str(ROOT/"tools")]
import sphere_equal_cyclic_search as cs
from rule_io import load_rule


class SphereEqualCyclicTests(unittest.TestCase):
    def test_degree23_square_invariant_system(self):
        s=cs.CyclicSystem(23,3,46)
        self.assertEqual(s.count,276)
        self.assertEqual(len(s.rows),91)

    def test_analytic_jacobian(self):
        s=cs.CyclicSystem(9,3,5)
        v=np.r_[np.linspace(.2,1.4,5),[.2,-.7,.3,1.]]
        f,J=s.residual(v,True)
        D=np.column_stack([(s.residual(v+1e-6*q)-s.residual(v-1e-6*q))/2e-6
                           for q in np.eye(len(v))])
        np.testing.assert_allclose(J,D,atol=2e-8,rtol=2e-8)

    def test_actual_equal_mass_cli(self):
        with tempfile.TemporaryDirectory() as work:
            cs.main(["--degree","3","--cyclic-order","3","--orbits","1",
                     "--seed","43","--seconds","4","--max-starts","4","--out",work])
            path=Path(work)/"CA-S2-03-6-PI-EQW.json"
            self.assertTrue(path.is_file())
            r=load_rule(path)
            X,W=np.asarray(r["nodes"]),np.asarray(r["weights"])
            self.assertEqual(float(np.ptp(W)),0.)
            self.assertTrue(cs.sg.valid(3,X,W,True))
            self.assertIn("--cyclic-order 3",r["reproduce"]["command"])


if __name__=="__main__":
    unittest.main()
