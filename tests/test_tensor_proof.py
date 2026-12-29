"""Existence proof of exact tensor-product rules by the 1D proof (tools/tensor_proof.py)."""

from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import tensor_proof
import verify_rigorous


def gl_tensor(d, m):
    x, w = np.polynomial.legendre.leggauss(m)
    grid = np.array(np.meshgrid(*([x] * d), indexing="ij")).reshape(d, -1).T
    wts = np.prod(np.array(np.meshgrid(*([w] * d), indexing="ij")).reshape(d, -1).T, axis=1)
    return grid, wts


class TensorProofTest(unittest.TestCase):
    def prove(self, dom, d, m, perturb=0.0):
        X, W = gl_tensor(d, m)
        W = W.copy()
        W[3] *= 1.0 + perturb
        Xq = [[Fraction(float(v)) for v in p] for p in X]
        return tensor_proof.prove(dom, 2 * m - 1, X.tolist(), W.tolist(), Xq, verify_rigorous.prove)

    def test_square_and_cube(self):
        for dom, d in (("square", 2), ("cube", 3)):
            res = self.prove(dom, d, 6)
            self.assertTrue(res["proved"])
            self.assertTrue(res["pos"])
            self.assertTrue(res["mode"].startswith("tensor%d" % d))

    def test_no_product_structure(self):
        self.assertIsNone(self.prove("square", 2, 6, perturb=1e-3))


if __name__ == "__main__":
    unittest.main()
