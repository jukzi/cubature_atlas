"""Unit tests for the gauss_kronrod interval rule family and generator."""

import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

try:
    import gauss_kronrod_rules as gk
except ImportError:
    gk = None
from rule_io import unpack_rule

DEFAULT_ORDERS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50)


# First Kronrod extension covering each interval row, including 201 and 501.
TABLE_DEGREES = (*range(1, 202, 2), 251, 383, 501, 751, 767, 769)
TABLE_ORDERS = {max(1, degree // 3) for degree in TABLE_DEGREES}
SAMPLE_ORDERS = tuple(sorted(TABLE_ORDERS.difference(DEFAULT_ORDERS)))


def expected_degree(m):
    """Exact polynomial degree of K_{2m+1}: 3m+1 for even m, 3m+2 for odd m."""
    return 3 * m + (2 if m % 2 else 1)


def legendre_residuals(xs, ws, max_deg):
    """Evaluate |sum_i w_i P_k(x_i) - int_{-1}^1 P_k(x) dx| for k = 0..max_deg."""
    p0 = np.ones_like(xs)
    p1 = xs.copy()
    errs = [abs(float(np.dot(ws, p0)) - 2.0)]
    if max_deg >= 1:
        errs.append(abs(float(np.dot(ws, p1))))
    for k in range(1, max_deg):
        p2 = ((2 * k + 1) * xs * p1 - k * p0) / (k + 1)
        errs.append(abs(float(np.dot(ws, p2))))
        p0 = p1
        p1 = p2
    return errs


class GaussKronrodTests(unittest.TestCase):
    def test_exact_degree_formula(self):
        deg_fn = gk.exact_degree if gk is not None else expected_degree
        self.assertEqual(deg_fn(1), 5)
        self.assertEqual(deg_fn(2), 7)
        self.assertEqual(deg_fn(3), 11)
        self.assertEqual(deg_fn(7), 23)
        self.assertEqual(deg_fn(10), 31)
        self.assertEqual(deg_fn(15), 47)
        self.assertEqual(deg_fn(20), 61)
        self.assertEqual(deg_fn(25), 77)
        self.assertEqual(deg_fn(30), 91)
        self.assertEqual(deg_fn(50), 151)
        if gk is not None:
            self.assertEqual(tuple(gk.DEFAULT_ORDERS), DEFAULT_ORDERS)

    def test_family_metadata_and_rule_files_present(self):
        fam_path = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "gauss_kronrod_1964", "family.json")
        with open(fam_path, encoding="utf8") as fh:
            fam = json.load(fh)
        self.assertEqual(fam["id"], "gauss_kronrod")
        self.assertEqual(fam["tag"], "GK")
        self.assertEqual(fam["role"], "literature")
        self.assertEqual(fam["quality"], "PI")
        self.assertIn("en", fam["name"])
        self.assertIn("de", fam["name"])
        self.assertIn("en", fam["description"])
        self.assertIn("de", fam["description"])
        self.assertTrue(fam["references"])

        rule_dir = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "gauss_kronrod_1964")
        found = sorted(fn for fn in os.listdir(rule_dir) if fn.startswith("CA-") and fn.endswith(".json"))
        expected = sorted(
            "CA-C1-%02d-%d-PI-GK.json" % (expected_degree(m), 2 * m + 1)
            for m in DEFAULT_ORDERS
        )
        optional = {"CA-C1-%02d-%d-PI-GK.json" % (expected_degree(m), 2 * m + 1)
                    for m in SAMPLE_ORDERS}
        self.assertEqual(sorted(set(found) - optional), expected)

    def test_stored_rules_properties_and_exact_degree(self):
        rule_dir = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "gauss_kronrod_1964")
        for m in DEFAULT_ORDERS + SAMPLE_ORDERS:
            deg = expected_degree(m)
            n = 2 * m + 1
            path = os.path.join(rule_dir, "CA-C1-%02d-%d-PI-GK.json" % (deg, n))
            if m in SAMPLE_ORDERS and not os.path.exists(path):
                continue
            with open(path, encoding="utf8") as fh:
                rule = unpack_rule(json.load(fh))
            xs = np.array([row[0] for row in rule["nodes"]], dtype=float)
            ws = np.array(rule["weights"], dtype=float)

            self.assertEqual(len(xs), n)
            self.assertEqual(rule["degree"], deg)
            self.assertEqual(rule["points"], n)
            self.assertEqual(rule["quality"], "PI")
            self.assertEqual(rule["symmetry"], "full")

            # Strictly interior, strictly increasing, symmetric, positive weights.
            self.assertTrue(np.all(xs > -1.0) and np.all(xs < 1.0))
            self.assertTrue(np.all(np.diff(xs) > 0.0))
            self.assertTrue(np.all(ws > 0.0))
            self.assertAlmostEqual(xs[m], 0.0, places=15)
            self.assertLess(np.max(np.abs(xs + xs[::-1])), 1e-15)
            self.assertLess(np.max(np.abs(ws - ws[::-1])), 1e-15)

            # Embedded Gauss-Legendre nodes must be at odd indices (1, 3, ..., 2m - 1).
            gx, _ = np.polynomial.legendre.leggauss(m)
            self.assertLess(np.max(np.abs(xs[1::2] - gx)), 1e-14)

            # Exact through degree deg (Legendre residuals ~ 1e-15), fails at deg + 1.
            errs = legendre_residuals(xs, ws, deg + 1)
            self.assertLess(max(errs[: deg + 1]), 1e-13, f"m={m} degree {deg} residual too large")
            self.assertGreater(errs[deg + 1], 1e-8, f"m={m} unexpectedly exact at degree {deg + 1}")

    @unittest.skipIf(gk is None, "python-flint is not installed")
    def test_cross_check_against_laurie_jacobi_kronrod(self):
        for m in (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50):
            nodes_arb, weights_arb = gk.gauss_kronrod_rule(m, prec=300)
            xs = np.array([float(v) for v in nodes_arb])
            ws = np.array([float(v) for v in weights_arb])
            b = gk.laurie_jacobi_kronrod(m, prec=300)
            self.assertTrue(all(float(v) > 0.0 for v in b[1:]))
            off = np.sqrt(np.array([float(v) for v in b[1:]]))
            jac = np.diag(off, 1) + np.diag(off, -1)
            evals, evecs = np.linalg.eigh(jac)
            lws = 2.0 * evecs[0, :] ** 2
            self.assertLess(np.max(np.abs(xs - evals)), 1e-14)
            self.assertLess(np.max(np.abs(ws - lws)), 1e-14)

    def test_k3_and_k7_match_patterson(self):
        # K_3 (m=1) and K_7 (m=3) match the 3- and 7-point Patterson rules.
        for deg, n in ((5, 3), (11, 7)):
            gk_path = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "gauss_kronrod_1964", "CA-C1-%02d-%d-PI-GK.json" % (deg, n))
            pa_path = os.path.join(ROOT, "rules", "literature", "1d", "interval", "sym", "patterson_1968", "CA-C1-%02d-%d-PI-PA.json" % (deg, n))
            with open(gk_path, encoding="utf8") as fh:
                r_gk = unpack_rule(json.load(fh))
            with open(pa_path, encoding="utf8") as fh:
                r_pa = unpack_rule(json.load(fh))
            self.assertLess(np.max(np.abs(np.array(r_gk["nodes"]) - np.array(r_pa["nodes"]))), 1e-15)
            self.assertLess(np.max(np.abs(np.array(r_gk["weights"]) - np.array(r_pa["weights"]))), 1e-15)


if __name__ == "__main__":
    unittest.main()
