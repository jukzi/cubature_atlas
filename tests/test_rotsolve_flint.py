"""Rotational search basis without mpmath; exact moments and torus rank."""
from pathlib import Path
import sys
import unittest

from flint import arb, arb_mat, fmpq, ctx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from rotsolve import block, moment


class RotationalBasisTest(unittest.TestCase):
    def test_exact_moments(self):
        self.assertEqual(moment('cylinder', 1, 2), fmpq(1, 6))
        self.assertEqual(moment('cone', 1, 2), fmpq(3, 14))
        self.assertEqual(moment('shell', 0, 2), fmpq(31, 140))
        self.assertEqual(moment('torus', 1, 0), fmpq(11, 2))
        self.assertEqual(moment('torus', 0, 1), fmpq(0))

    def test_basis_rank_and_precision(self):
        prec = ctx.prec
        for dom, even, rank in [('cylinder', True, 10), ('cone', False, 20),
                                ('shell', True, 10), ('torus', True, 7)]:
            ex, coeff = block(dom, 7, 0, even)
            self.assertEqual(len(coeff), rank)
            with ctx.workprec(160):
                gram = arb_mat([[arb(moment(dom, j + k, c + d))
                                 for k, d in ex] for j, c in ex])
                matrix = arb_mat(coeff.tolist())
                product = matrix * gram * matrix.transpose()
                got = np.array([[float(product[i, j]) for j in range(rank)]
                                for i in range(rank)])
                np.testing.assert_allclose(got, np.eye(rank), atol=1e-10)
        self.assertEqual(ctx.prec, prec)


if __name__ == '__main__':
    unittest.main()
