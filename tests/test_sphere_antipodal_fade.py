"""Portable pair-fade tests using only the stock spherical search API."""
import itertools
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"code"), str(ROOT/"tools")]
import sphere_antipodal_fade as af
from rule_io import load_rule, write_rule


class SphereAntipodalFadeTests(unittest.TestCase):
    def test_frozen_column_remains_fixed(self):
        class LinearSystem:
            def residual(self, v, jac=False):
                f = np.array([v[0] + v[1] - .5])
                return (f, np.ones((1, 2))) if jac else f

            def unpack(self, v):
                return np.exp(v[:1]), np.array([1.]), np.array([0.])

        z = af.solve_fixed(LinearSystem(), np.array([0., .4]), 0, -.2,
                           time.monotonic() + 2)
        self.assertIsNotNone(z)
        self.assertEqual(z[0], -.2)
        self.assertLessEqual(abs(z.sum() - .5), 2e-13)

    def test_delete_pair_renormalizes_remaining_mass(self):
        class Capture(af.sg.System):
            def solve(self, v, deadline, maxeval=100):
                return v

        system = Capture(3, True, False)
        v = np.r_[np.log([1., 2., 3.]), [.3, .7, 1.], [.1, .2, .5]]
        z = af.delete_pair(system, v, 1, time.monotonic()+2)
        w, t, p = system.unpack(z)
        self.assertTrue(np.isclose(2*w.sum(), af.sg.V))
        np.testing.assert_allclose(t, [.3, 1.])
        np.testing.assert_allclose(p, [.1, .5])

    def test_candidate_order_has_no_duplicates(self):
        system = af.sg.System(3, True, False)
        X = af.sg.STARTS["fibonacci"](8, 42)[0]
        W = np.arange(1., 9.)
        v = system.pack(X, W)
        order = af.candidate_order(system, v)
        self.assertEqual(order[0], 0)
        self.assertEqual(sorted(order), list(range(len(W))))

    def test_actual_cli_reduces_a_pair(self):
        # The familiar 14-node Lebedev degree-five rule, with exact positive
        # weights, is redundant for degree three. Its pair reduction exercises
        # all CLI, fixed-weight, nonlinear, validation and output paths.
        X = np.r_[np.eye(3), -np.eye(3),
                  np.array(list(itertools.product((-1,1), repeat=3)))/math.sqrt(3)]
        W = af.sg.V * np.r_[np.full(6, 1/15), np.full(8, 3/40)]
        self.assertTrue(af.sg.valid(5, X, W, False))
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = folder/"CA-S2-05-14-PI-MPC.json"
            write_rule(source, dict(id=source.stem, domain="sphere", family=af.FAMILY,
                                   degree=5, points=14, dimension=3, quality="PI",
                                   status="proposed", origin="found", nodes=X.tolist(),
                                   weights=W.tolist(), author="Regression fixture"))
            af.main(["--degree", "3", "--from-rule", str(source),
                     "--out", str(folder/"out"), "--seconds", "15",
                     "--pair-seconds", "6", "--max-removals", "1"])
            files = list((folder/"out").glob("CA-S2-03-12-PI-MPC.json"))
            self.assertEqual(len(files), 1)
            result = load_rule(files[0])
            self.assertTrue(af.sg.valid(3, np.array(result["nodes"]),
                                        np.array(result["weights"]), False))


if __name__ == "__main__":
    unittest.main()
