"""The mapped normalized theoretical weights differentiate correctly."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from ball_tw_orthogonal import TW


class BallTWOrthogonalTests(unittest.TestCase):
    def test_mapped_weight_jacobian(self):
        p = np.random.default_rng(42).normal(size=(5, 3)) * 0.4
        for central in (True, False):
            with self.subTest(central=central):
                s = TW(5, central)
                r, J = s.eval(p)
                h = 1e-6
                jj = np.column_stack(
                    [
                        (
                            s.eval(p + h * e.reshape(p.shape))[0]
                            - s.eval(p - h * e.reshape(p.shape))[0]
                        )
                        / (2 * h)
                        for e in np.eye(p.size)
                    ]
                )
                np.testing.assert_allclose(J, jj, atol=1e-8, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
