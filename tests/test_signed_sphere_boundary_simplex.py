"""Regressions for mixed-sign sphere and positive boundary-simplex proof paths."""
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_4d
import verify_rigorous
import verify_sphere


def signed_permutation_rule(orbits):
    nodes, weights = [], []
    for rep, weight in orbits:
        points = {tuple(x * s for x, s in zip(p, signs))
                  for p in permutations(map(Fraction, rep))
                  for signs in product((-1, 1), repeat=3)}
        nodes.extend(sorted(points))
        weights.extend([Fraction(weight)] * len(points))
    return nodes, weights


class SignedSphereBoundarySimplexTests(unittest.TestCase):
    def assert_verdict(self, quality, stored, exist):
        result = dict(quality=quality, stored=stored, exist=exist)
        self.assertEqual(verify_rigorous.verdict(result), (True, True), result)

    def test_pentatope_boundary_without_full_symmetry(self):
        # Rasputin 1986, equation (5.5) on the canonical 4-simplex.
        a = Fraction("0.591751709536137")
        b = Fraction("0.2320130679191507")
        nodes = [tuple(a if j == i else Fraction(0) for j in range(4))
                 for i in range(4)] + [(b,) * 4]
        weights = [Fraction("0.003966326495188785")] * 4 + [Fraction("0.025801360685911524")]
        stored, exist = verify_4d.check("pentatope", 2, nodes, weights)
        self.assert_verdict("PI", stored, exist)
        self.assertEqual(stored["margin_exact"], 0)
        self.assertEqual(exist["mode"], "singleton-krawczyk")
        self.assertEqual(exist["equations"], 15)
        self.assertLess(exist["dist"], 1e-12)

        bad_weights = weights.copy()
        bad_weights[0] += Fraction(1, 100000)
        stored, exist = verify_4d.check("pentatope", 2, nodes, bad_weights)
        self.assertFalse(verify_rigorous.verdict(dict(quality="PI", stored=stored, exist=exist))[0])
        exterior = nodes.copy()
        exterior[0] = (a, Fraction(-1, 10000), Fraction(0), Fraction(0))
        self.assertIsNone(verify_4d.singleton_orbits("pentatope", exterior, weights,
                                                     allow_simplex_boundary=True))

    def test_stoyanova_negative_orbit_with_positive_total_mass(self):
        # Stoyanova 1992, equation (9); same decimal orbit representatives
        # and per-node weights as the independently evaluated 98-node rule.
        orbits = [
            (("1", "0", "0"), "-0.2030928584138856"),
            (("0.9797617595639768", "0.20016716637875473", "0"), "0.17829970426985284"),
            (("0.7071067811865476", "0.7071067811865476", "0"), "0.08440222687330311"),
            (("0.8267204797412161", "0.5111901533692625", "0.2349848409467371"), "0.14939565064798216"),
            (("0.5773502691896257",) * 3, "0.1652396135979047"),
        ]
        nodes, weights = signed_permutation_rule(orbits)
        self.assertEqual(len(nodes), 98)
        verify_sphere.bind(verify_rigorous)
        stored, exist = verify_sphere.check(15, nodes, weights)
        self.assert_verdict("NI", stored, exist)
        self.assertFalse(exist["pos"])
        self.assertTrue(exist["neg"])
        self.assertEqual(exist["mode"], "sym48")
        self.assertLess(exist["dist"], 1e-12)

    def test_signed_orbit_with_free_chart_directions(self):
        # Two degree-three octahedra in different orientations remain exact
        # when combined with coefficients -1/4 and 5/4. The common symmetry
        # is inversion, so the negative-weight chart directions are free.
        P = [tuple(Fraction(int(i == j) * k) for i in range(3))
             for j in range(3) for k in (-1, 1)]
        M = [[Fraction(-2,3), Fraction(2,15), Fraction(11,15)],
             [Fraction(2,3), Fraction(-1,3), Fraction(2,3)],
             [Fraction(1,3), Fraction(14,15), Fraction(2,15)]]
        Q = [tuple(sum(a*b for a,b in zip(row,p)) for row in M) for p in P]
        pi = Fraction("3.141592653589793238462643383279502884")
        weights = [-pi/6] * 6 + [5*pi/6] * 6
        verify_sphere.bind(verify_rigorous)
        stored, exist = verify_sphere.check(3, P + Q, weights)
        self.assert_verdict("NI", stored, exist)
        self.assertEqual(exist["mode"], "sym2")
        wrong = weights.copy()
        wrong[0] += Fraction(1, 10000)
        stored, exist = verify_sphere.check(3, P + Q, wrong)
        self.assertFalse(stored["res_ok"])


if __name__ == "__main__":
    unittest.main()
