"""Unit tests for the stored Gauss tables, the product rules made from them and their proof."""

import json
import os
import sys
import unittest
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import gauss_proof
import gauss_tables
from build_atlas import moment_residual
from verify_gauss_tables import check_proof

DOMAINS = ("interval", "square", "triangle", "cube", "tetra", "pyramid")


def exact(rule):
    return [[Fraction(repr(v)) for v in p] for p in rule[0]], [Fraction(repr(v)) for v in rule[1]]


class GaussLegendreTests(unittest.TestCase):
    def test_tables_match_numpy_legendre(self):
        T = gauss_tables.load_tables()
        for m in range(1, 40):
            x, w = np.polynomial.legendre.leggauss(m)
            self.assertLess(np.abs(np.array(T[0][m][0]) - x).max(), 1e-13)
            self.assertLess(np.abs(np.array(T[0][m][1]) - w).max(), 1e-13)

    def test_tables_cover_the_atlas(self):
        T = gauss_tables.load_tables()
        for a in (0, 1, 2):
            self.assertEqual(sorted(T[a]), list(range(1, 102)))

    def test_product_rules_are_exact(self):
        for dom in DOMAINS:
            for m in (1, 2, 5):
                P, W = gauss_tables.product_rule(dom, m)
                self.assertEqual(len(W), m ** gauss_tables.DIM[dom] if dom != "interval" else m)
                self.assertGreater(min(W), 0)
                res = moment_residual(dom, 2 * m - 1, np.array(P), np.array(W))
                self.assertLess(res, 1e-13, "%s m=%d" % (dom, m))

    def test_stored_rule_files_are_the_products_of_the_tables(self):
        for dom, n in (("interval", 7), ("square", 7), ("triangle", 9)):
            m = (n + 1) // 2
            P, W = gauss_tables.product_rule(dom, m)
            name = "CA-%s-%02d-%d-PI-GL" % (gauss_tables.SYM[dom], n, len(W))
            path = os.path.join(ROOT, "rules", "gauss_legendre", dom, name + ".json")
            if not os.path.exists(path):
                self.skipTest("rule files of the family are not stored yet")
            with open(path, encoding="utf8") as fh:
                rule = json.load(fh)
            self.assertEqual([row[:-1] for row in rule["nodes"]], P)
            self.assertEqual([row[-1] for row in rule["nodes"]], W)

    def test_family_is_protected(self):
        with open(os.path.join(ROOT, "rules", "gauss_legendre", "family.json"), encoding="utf8") as fh:
            fam = json.load(fh)
        self.assertEqual(fam["role"], "gauss")
        self.assertEqual(fam["tag"], "GL")

    def test_table_proof_belongs_to_the_tables(self):
        self.assertEqual(check_proof(), "")

    def test_product_proof_for_all_domains(self):
        for dom in DOMAINS:
            P, W = gauss_tables.product_rule(dom, 6)
            X, Wq = exact((P, W))
            stored, exist = gauss_proof.gauss_product_proof(dom, 11, X, Wq)
            self.assertTrue(stored["res_ok"], dom)
            self.assertTrue(exist["proved"] and exist["pos"] and exist["inside"], dom)
            self.assertEqual(exist["quality_proved"], "PI")
            self.assertLess(exist["dist"], 1e-14, dom)

    def test_product_proof_sees_a_wrong_weight(self):
        P, W = gauss_tables.product_rule("cube", 4)
        X, Wq = exact((P, W))
        Wq[3] += Fraction(1, 10 ** 6)
        stored, exist = gauss_proof.gauss_product_proof("cube", 7, X, Wq)
        self.assertFalse(stored["res_ok"])
        self.assertGreater(exist["dist"], 5e-7)

    def test_proof_sees_a_wrong_node(self):
        P, W = gauss_tables.product_rule("square", 5)
        P[7][0] += 1e-6
        X, Wq = exact((P, W))
        stored, exist = gauss_proof.gauss_product_proof("square", 9, X, Wq)
        self.assertGreater(exist["dist"], 5e-7)
        self.assertFalse(stored["res_ok"])


if __name__ == "__main__":
    unittest.main()
