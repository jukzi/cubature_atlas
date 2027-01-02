"""Tests for fixed-weight torus D2h Fourier fits."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.optimize._numdiff import approx_derivative

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from torus_equal_d2h_rings import meridian_quantiles, residual_jacobian, run, torus_basis
from rule_io import load_rule
import build_atlas as atlas


class TorusEqualD2hTests(unittest.TestCase):
    def test_area_quantiles(self):
        target = np.linspace(0, np.pi, 101)
        v = meridian_quantiles(target)
        np.testing.assert_allclose(v + .5 * np.sin(v), target, atol=1e-14)
        self.assertTrue(np.all(np.diff(v) > 0))

    def test_mixed_orbit_jacobian(self):
        q = 7
        U = np.array([np.nan, 0., np.nan, np.pi/2])
        V = np.array([np.nan, np.nan, 0., np.pi])
        w = np.array([8., 4., 4., 2.])/18
        blocks = [b for b in torus_basis(q) if b[0] % 2 == 0]
        order = np.arange(q+1)
        z = np.array([.37, .82, 1.17, 2.23])
        f = lambda z: residual_jacobian(z, U, V, w, blocks, order)
        J = residual_jacobian(z, U, V, w, blocks, order, True)
        np.testing.assert_allclose(J, approx_derivative(f, z), atol=1e-7, rtol=1e-7)
        self.assertEqual(len(f(z)), 15)

    def test_real_solver_low_degrees(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            for q, n, seed in [(3, 12, 31003), (5, 32, 31005)]:
                run(q, seed, 6, [n], out)
                path = out / f"CA-Q3-{q:02d}-{n}-PI-SEQW.json"
                r = load_rule(path)
                r["_path"] = str(path)
                self.assertEqual(atlas._check_rule_data(
                    "symmetric_equal_weights", "SEQW", "PI", "torus",
                    r, path.name, require_proof=False), [])


if __name__ == "__main__":
    unittest.main()
