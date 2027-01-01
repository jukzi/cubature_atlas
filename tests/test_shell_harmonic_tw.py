"""Check the analytic normalized-density derivative in the shell basis."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import shell_harmonic_tw as shell


class ShellHarmonicTests(unittest.TestCase):
    def test_directional_jacobian(self):
        q = 6
        rng = np.random.default_rng(42)
        p = rng.uniform(.25, 2.8, (8, 3))
        direction = rng.normal(size=p.shape)
        direction /= np.linalg.norm(direction)
        rows = np.array([(l, k, m, s) for l in range(0, q + 1, 2)
                         for k in range((q-l)//2+1) for m in range(l+1)
                         for s in range(1+(m>0)) if l or k])
        A = shell.radial(q)
        reference = getattr(shell.moment, "py_func", shell.moment)
        for tw in (False, True):
            value, jac = reference(p, rows, A, q, True, tw)
            plus, _ = reference(p + 1e-6*direction, rows, A, q, False, tw)
            minus, _ = reference(p - 1e-6*direction, rows, A, q, False, tw)
            np.testing.assert_allclose(jac@direction.ravel(), (plus-minus)/2e-6,
                                       rtol=2e-6, atol=1e-8)
            self.assertTrue(np.isfinite(value).all())
