"""Proof regression for compact pentatope rules with two independent swaps."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d as v

# Paired-coordinate averages of the eight-node cubic candidate.
ROWS = [
    ("0.14285714285714288", "0.14285714285714288", "0.002000001038662945", "0.5694285703899085", "0.004313652012593385"),
    ("0.14285714285714288", "0.14285714285714288", "0.5694285703899085", "0.002000001038662945", "0.004313652012593385"),
    ("0.05600896216096197", "0.12379050609926705", "0.34820501282025196", "0.34820501282025196", "0.007172308983750056"),
    ("0.07834283342504728", "0.36044463237047386", "0.1003839509170025", "0.1003839509170025", "0.006934089339730221"),
    ("0.14285714285714285", "0.5694285714616505", "0.14285714285714285", "0.14285714285714285", "0.004313651980003405"),
    ("0.14285714285714285", "0.0019999999669209623", "0.14285714285714285", "0.14285714285714285", "0.004313651980003405"),
    ("0.4307346421442148", "0.0177655492072665", "0.2668671297206261", "0.2668671297206261", "0.002790216161379445"),
    ("0.4951931901476069", "0.15955524988216752", "0.09284815504402905", "0.09284815504402905", "0.007515444196613366"),
]
X = [tuple(Fraction(c) for c in r[:4]) for r in ROWS]
W = [Fraction(r[-1]) for r in ROWS]


class PairSwapSimplexTests(unittest.TestCase):
    def test_single_swap_exterior_orbit(self):
        # A negative barycentric coordinate is compatible with PO symmetry.
        x = tuple(Fraction(k, 10) for k in (-1, 2, 3, 5))
        y = (x[1], x[0], *x[2:])
        w = Fraction(1, 48)
        orbits, pairs = v.detect_paired_simplex_orbits([x, y], [w, w])
        self.assertEqual(pairs, ((0, 1),))
        self.assertEqual(len(orbits), 1)
        self.assertEqual(len(v.PairSimplexBasis(5, pairs).exps), 80)
        self.assertIsNone(v.paired_simplex_orbits([x], [w], pairs))
        self.assertIsNone(v.paired_simplex_orbits([x, y], [w, 2*w], pairs))

    def test_exact_paired_invariants(self):
        basis = v.PairSimplexBasis(3, ((1,4),(2,3)))
        self.assertEqual(len(basis.exps), 16)
        self.assertEqual(len(set(basis.exps)), 16)
        self.assertTrue(all(sum(a)==3 for a in basis.exps))
        self.assertTrue(all(a[1]<=a[4] and a[2]<=a[3] for a in basis.exps))

    def test_cubic_rule_proved(self):
        orbits, pairs = v.detect_paired_simplex_orbits(X,W)
        self.assertEqual(pairs, ((1,4),(2,3)))
        self.assertEqual(sorted(len(o.points) for o,_,_,_ in orbits), [1,1,1,1,2,2])
        stored, exist = v.check("pentatope", 3, X, W)
        self.assertTrue(stored["res_ok"],stored)
        self.assertTrue(exist["proved"],exist)
        self.assertEqual(exist["equations"],16)
        self.assertEqual(exist["quality_proved"],"PI")
        self.assertLess(exist["dist"],1e-14)
        self.assertLess(stored["res_bound"],1e-14)

    def test_missing_and_unequal_pairs_rejected(self):
        pairs=((1,4),(2,3))
        self.assertIsNone(v.paired_simplex_orbits(X[1:],W[1:],pairs))
        wrong = W[:]
        wrong[0] += Fraction(1,10000)
        self.assertIsNone(v.paired_simplex_orbits(X,wrong,pairs))
        # Invariant equations cannot conceal a wrong total integral.
        stored, _ = v.check("pentatope",3,X,[w*2 for w in W])
        self.assertFalse(stored["res_ok"],stored)


if __name__ == "__main__":
    unittest.main()
