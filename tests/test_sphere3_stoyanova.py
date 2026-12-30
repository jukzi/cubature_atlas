"""Regression for a signed algebraic sphere rule with singular free-node Jacobian."""
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sphere3_stoyanova import prove_stoyanova
from verify_4d import radial_check, radial_volume_scale


def published_rule():
    # Independently evaluated decimal representatives of Stoyanova's
    # published equation (9); weights use the physical area of S^3.
    representatives = [
        (("0", "0", "0", "1"), "0.08126339161645148"),
        (("0", "0", "0.5452881157292497", "0.8382486927186015"), "-0.8320096750027157"),
        (("0", "0", "0.7071067811865476", "0.7071067811865476"), "0.33383987971593665"),
        (("0", "0.10795256298326716", "0.5120748602850957", "0.8521300262338743"), "0.22735657125073652"),
        (("0", "0.5773502691896257", "0.5773502691896257", "0.5773502691896257"), "0.0811400676033747"),
        (("0.4330127018922193", "0.4330127018922193", "0.4330127018922193", "0.6614378277661477"), "0.12731764810677126"),
        (("0.5",) * 4, "-0.21149152288048625"),
    ]
    nodes, weights = [], []
    for rep, weight in representatives:
        points = sorted({tuple(v*s for v,s in zip(p, signs))
                         for p in set(permutations(map(F, rep)))
                         for signs in product((-1, 1), repeat=4)})
        nodes.extend(points)
        weights.extend([F(weight)] * len(points))
    return nodes, weights


class StoyanovaSphere3ProofTests(unittest.TestCase):
    def test_exact_signed_algebraic_witness(self):
        nodes, weights = published_rule()
        self.assertEqual(len(nodes), 384)
        stored, exist = radial_check("sphere3", 15, nodes, weights)
        self.assertTrue(stored["res_ok"], stored)
        self.assertEqual(stored["quality_exact"], "NI")
        self.assertTrue(exist["proved"], exist)
        self.assertEqual(exist["quality_proved"], "NI")
        self.assertEqual(exist["mode"], "exact-stoyanova-orbits")
        self.assertEqual(exist["orbits"], 7)
        self.assertLess(exist["dist"], 1e-12)
        self.assertTrue(exist["neg"])
        self.assertFalse(exist["pos"])

    def test_refuse_nonmatching_or_unsupported_rule(self):
        nodes, weights = published_rule()
        _, _, volume, _ = radial_volume_scale(True)
        norm = [w / volume for w in weights]
        self.assertIsNone(prove_stoyanova(16, nodes, norm))
        self.assertIsNone(prove_stoyanova(15, nodes[:-1], norm[:-1]))
        bad_nodes = nodes.copy()
        bad_nodes[0] = bad_nodes[1]
        self.assertIsNone(prove_stoyanova(15, bad_nodes, norm))
        bad_nodes[0] = tuple(x + F(1, 100000) for x in nodes[0])
        self.assertIsNone(prove_stoyanova(15, bad_nodes, norm))
        bad_weights = norm.copy()
        bad_weights[0] += F(1, 100000)
        self.assertIsNone(prove_stoyanova(15, nodes, bad_weights))


if __name__ == "__main__":
    unittest.main()
