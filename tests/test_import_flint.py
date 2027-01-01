"""High-precision import helpers and small numerical reference cases."""
from pathlib import Path
import sys
import unittest
import numpy as np
from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'tools')]
from import_gauss_hermite import rule
from import_degani_gaussian_plane import refine
from import_pinkse_gaussian import decode
from import_popov_2008 import expand as popov2008
from import_popov_2023 import expand as popov2023
from import_precision import precision, unique_points
from import_gaussian_plane_literature import PH75, refine as refine_orbits, expand, residual


class FlintImportTest(unittest.TestCase):
    def test_gauss_hermite(self):
        previous = ctx.prec
        nodes, weights = rule(7)
        self.assertAlmostEqual(sum(weights), np.sqrt(np.pi), places=14)
        self.assertAlmostEqual(np.dot(weights, np.array(nodes)**2), np.sqrt(np.pi)/2, places=14)
        self.assertEqual(ctx.prec, previous)

    def test_analytic_jacobian(self):
        _, _, res = refine([('1.00001','0','0.7854'),('0','0.99999','0.78539')], None, 3)
        self.assertLess(float(res.upper()), 1e-30)

    def test_planar_orbit_refinement(self):
        degree, rows = next(iter(PH75.values()))
        refined, shift = refine_orbits(rows, degree)
        self.assertLess(float(shift), 1e-9)
        self.assertLess(float(residual(expand(refined), degree)), 1e-17)

    def test_zero_weight_orbits_omitted(self):
        self.assertEqual(len(popov2008(24)), 212)
        self.assertEqual(len(popov2023(30)), 332)
        self.assertTrue(all(row[-1] > 0 for row in popov2008(24)))

    @precision(120)
    def test_binary320_and_orbits(self):
        b = ((16383 << 304) + (1 << 302)).to_bytes(40, 'little')
        value = decode(b)
        self.assertEqual(value, arb(5)/4)
        self.assertEqual(decode(bytes(40)), 0)
        self.assertEqual(len(unique_points([(value, 0), (value, -0), (-value, 0)])), 2)


if __name__ == '__main__':
    unittest.main()
