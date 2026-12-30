"""Small analytic-Jacobian and moment tests for the cylinder/cone solver."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from round_volume_search import System, moment_exact, orthogonal_modes, orbits_from_counts
from volume_proof import moment_over_pi

class RoundVolumeTests(unittest.TestCase):
    def test_exact_monomials(self):
        for dom in ("cylinder", "cone"):
            for a in range(5):
                for b in range(5-a):
                    for c in range(5-a-b):
                        expected = moment_over_pi(dom, a, b, c)
                        expected = expected/2 if dom=="cylinder" else expected*3
                        self.assertEqual(moment_exact(dom,a,b,c),expected)

    def test_jacobi_jacobians(self):
        for dom,counts in (("cylinder",[1,1,1,1,0,1,1,1]),("cone",[1,1,1,1])):
            for q in (5,9):
                S=System(dom,q,orbits_from_counts(dom,counts),"jacobi")
                x=S.start(np.random.default_rng(42))
                np.testing.assert_allclose(S.evaluate(x,True),approx_derivative(S.evaluate,x),rtol=1e-6,atol=5e-8)

    def test_invariant_dimensions(self):
        self.assertEqual([len(orthogonal_modes("cylinder",q)) for q in (5,7,9,11)],[7,13,22,34])
        self.assertEqual([len(orthogonal_modes("cone",q)) for q in (5,7,9,11)],[14,26,44,68])

if __name__=="__main__":
    unittest.main()
