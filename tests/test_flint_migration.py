"""Regression tests for the high-precision FLINT-only numerical path."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "code")]
import verify_4d
import newton_cotes
import precompute_reference_integrals as references
from import_ball_literature import radial_rule


class FlintMigrationTests(unittest.TestCase):
    def test_exact_dyadic_preconditioner_certified_by_arb(self):
        F = Fraction
        A = [[F(2, 3), F(5, 7)], [F(3, 11), F(4, 9)]]
        Y = verify_4d.precise_inverse(A, 2)
        bound = verify_4d.residual_product(Y, A, 2)
        for i in range(2):
            for j in range(2):
                exact = abs(F(int(i == j)) - sum(Y[i][k] * A[k][j] for k in range(2)))
                self.assertLessEqual(exact, bound[i][j])
                self.assertLess(bound[i][j], F(1, 10**45))
        f = [F(1, 13), F(-1, 17)]
        _, upper = verify_4d.apply_vector(Y, f, 2)
        for i in range(2):
            self.assertLessEqual(abs(sum(Y[i][j]*f[j] for j in range(2))), upper[i])

    def test_newton_cotes_serialization_retains_requested_precision(self):
        for m in (2, 20, 250):
            rule = next(newton_cotes.records([m]))
            digits = max(110, m//3 + 40)
            for original, serialized in zip(newton_cotes.weights(m), rule["weights"]):
                approx = Fraction(str(serialized))
                self.assertLessEqual(abs(original-approx), abs(original)*Fraction(1,10**(digits-2)))

    def test_radial_jacobi_exact_degrees(self):
        for m in (1, 2, 4, 8, 16):
            x,w = radial_rule(m)
            self.assertTrue(np.all(w > 0) and np.all((0 < x)&(x < 1)))
            for k in range(2*m):
                self.assertAlmostEqual(float(w@x**(2*k)), 1/(2*k+3), places=14)

    def test_reference_values_are_unchanged(self):
        text = (ROOT / "site_template/index.html").read_text()
        start = text.index("var REFERENCE_INTEGRALS=")+len("var REFERENCE_INTEGRALS=")
        table = json.JSONDecoder().raw_decode(text[start:])[0]
        with ctx.workdps(60):
            for dom in references.DOMAINS:
                for k in references.functions(dom):
                    expected = references.analytic(dom,k)
                    if expected is not None:
                        actual=arb(table[dom][k]["val"])
                        self.assertTrue(abs(actual-expected)<=abs(expected)*arb("1e-16")+arb("1e-19"),(dom,k))
            references.check_round_domains(table)
            references.check_shell_cylinder(table)
            references.check_prism_pyramid(table)


if __name__ == "__main__":
    unittest.main()
