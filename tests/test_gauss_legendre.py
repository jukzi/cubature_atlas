"""Unit tests for the Gauss product rules, the stored rule files and their proof."""

import json
import os
import sys
import unittest
from pathlib import Path
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import gauss_proof
from rule_paths import domain_directory
from build_atlas import gauss_jacobi, moment_residual

DOMAINS = ("interval", "square", "triangle", "cube", "tetra", "pyramid")


def tables(m):
    """Double precision tables of the weights (1 - t)^a, a = 0, 1, 2, from numpy and Golub-Welsch (good to about 1e-14)."""
    x, w = np.polynomial.legendre.leggauss(m)
    return {0: ([float(v) for v in x], [float(v) for v in w]), 1: gauss_jacobi(m, 1.0), 2: gauss_jacobi(m, 2.0)}


def product_rule(dom, m):
    return gauss_proof.product_rule(dom, m, tables(m))


def exact(rule):
    return [[Fraction(repr(v)) for v in p] for p in rule[0]], [Fraction(repr(v)) for v in rule[1]]


class GaussLegendreTests(unittest.TestCase):
    def test_product_rules_are_exact(self):
        for dom in DOMAINS:
            for m in (1, 2, 5):
                P, W = product_rule(dom, m)
                self.assertEqual(len(W), m ** {'interval': 1, 'square': 2, 'triangle': 2}.get(dom, 3) if dom != "interval" else m)
                self.assertGreater(min(W), 0)
                res = moment_residual(dom, 2 * m - 1, np.array(P), np.array(W))
                self.assertLess(res, 1e-13, "%s m=%d" % (dom, m))

    def test_stored_rule_files_agree_with_the_product_rules(self):
        for dom, n in (("interval", 7), ("interval", 9)):
            m = (n + 1) // 2
            P, W = product_rule(dom, m)
            name = "CA-%s-%02d-%d-PI-GL" % ({'interval': 'C1', 'square': 'C2', 'triangle': 'T2'}[dom], n, len(W))
            path = os.path.join(domain_directory(os.path.join(ROOT, "rules"), "gauss_legendre", dom), name + ".json")
            if not os.path.exists(path):
                self.skipTest("rule files of the family are not stored yet")
            with open(path, encoding="utf8") as fh:
                rule = json.load(fh)
            self.assertLess(np.abs(np.array([row[:-1] for row in rule["nodes"]]) - np.array(P)).max(), 1e-12)
            self.assertLess(np.abs(np.array([row[-1] for row in rule["nodes"]]) - np.array(W)).max(), 1e-12)

    def test_no_multidimensional_product_files_in_atlas(self):
        for dom in DOMAINS[1:]:
            directory = domain_directory(Path(ROOT)/"rules", "gauss_legendre", dom)
            self.assertFalse(list(directory.glob("CA-*.json")))
        from prepare_pr_rules import has_matching_proof
        for dom, code in (("triangle", "T2"), ("square", "C2")):
            folder = Path(ROOT)/"rules"/"minimal_pointcount_for_degree_n_PI"/dom
            self.assertFalse((folder/f"CA-{code}-151-5776-PI-MPC.json").exists())
            candidates = [p for p in folder.glob("CA-*.json")
                          if int(p.stem.split("-")[2]) >= 151 and int(p.stem.split("-")[3]) < 5776]
            self.assertTrue(any(has_matching_proof(path) for path in candidates), dom)


    def test_family_is_protected(self):
        with open(os.path.join(ROOT, "rules", "literature", "1d", "gauss_legendre_1814", "family.json"), encoding="utf8") as fh:
            fam = json.load(fh)
        self.assertEqual(fam["role"], "gauss")
        self.assertEqual(fam["tag"], "GL")

    def test_high_interval_sample_and_perturbed_weight(self):
        sys.path.insert(0, os.path.join(ROOT, "code"))
        try:
            from gauss_rules import interval_sample
        except ImportError:
            self.skipTest("python-flint is not installed")
        finally:
            sys.path.pop(0)
        x, w = exact(interval_sample(385))
        stored, exist = gauss_proof.gauss_product_proof("interval", 769, x, w)
        self.assertTrue(stored["res_ok"] and exist["proved"])
        self.assertLess(exist["dist"], 1e-15)
        w[3] += Fraction(1, 10**6)
        stored, exist = gauss_proof.gauss_product_proof("interval", 769, x, w)
        self.assertFalse(stored["res_ok"])
        self.assertGreater(exist["dist"], 5e-7)

    def test_product_proof_for_all_domains(self):
        for dom in DOMAINS:
            P, W = product_rule(dom, 6)
            X, Wq = exact((P, W))
            stored, exist = gauss_proof.gauss_product_proof(dom, 11, X, Wq)
            self.assertTrue(stored["res_ok"], dom)
            self.assertTrue(exist["proved"] and exist["pos"] and exist["inside"], dom)
            self.assertEqual(exist["quality_proved"], "PI")
            self.assertLess(exist["dist"], 1e-13, dom)

    def test_product_proof_sees_a_wrong_weight(self):
        P, W = product_rule("cube", 4)
        X, Wq = exact((P, W))
        Wq[3] += Fraction(1, 10 ** 6)
        stored, exist = gauss_proof.gauss_product_proof("cube", 7, X, Wq)
        self.assertFalse(stored["res_ok"])
        self.assertGreater(exist["dist"], 5e-7)

    def test_proof_sees_a_wrong_node(self):
        P, W = product_rule("square", 5)
        P[7][0] += 1e-6
        X, Wq = exact((P, W))
        stored, exist = gauss_proof.gauss_product_proof("square", 9, X, Wq)
        self.assertGreater(exist["dist"], 5e-7)
        self.assertFalse(stored["res_ok"])


if __name__ == "__main__":
    unittest.main()
