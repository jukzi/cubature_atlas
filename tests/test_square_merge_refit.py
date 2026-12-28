"""Regression tests for close-node merging followed by a full D4 moment refit."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import square_merge_refit as merge_refit
from rule_io import load_rule, write_rule
from square_elim import monomial_error


class SquareMergeRefitTests(unittest.TestCase):
    def test_weighted_merge_conserves_mass_and_first_moments(self):
        x = np.array([[.2, .4], [.2 + 1e-7, .4], [-.3, .7]])
        w = np.array([.1, .2, .3])
        merged_x, merged_w = merge_refit.merge(x, w, 2e-7)
        self.assertEqual(len(merged_x), 2)
        np.testing.assert_allclose(merged_w.sum(), w.sum(), atol=1e-15)
        np.testing.assert_allclose(merged_w @ merged_x, w @ x, atol=1e-15)

    def test_refit_coalesces_full_d4_rule(self):
        x = []
        a = 1.0 / np.sqrt(3.0)
        # Two four-node diagonal orbits approach the same Gauss product orbit.
        for r in (a - 5e-7, a + 5e-7):
            x.extend((sx * r, sy * r) for sx in (-1, 1) for sy in (-1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "CA-C2-03-8-PI-MSYM.json"
            output = Path(tmp) / "nested" / "CA-C2-03-4-PI-MSYM.json"
            rule = dict(
                id=source.stem, family="minimal_fully_symmetric", domain="square",
                degree=3, dimension=2, points=8, quality="PI", symmetry="full",
                origin="found", method="test start", nodes=x, weights=[0.5] * 8,
            )
            write_rule(source, rule)
            original = source.read_bytes()
            with patch.object(sys, "argv", ["square_merge_refit.py", str(source),
                                           "--tol", "2e-6", "--out", str(output)]):
                merge_refit.main()
            self.assertEqual(source.read_bytes(), original)
            result = load_rule(output)
            self.assertEqual(result["points"], 4)
            self.assertGreater(min(result["weights"]), 0)
            self.assertLess(monomial_error(3, np.array(result["nodes"]), np.array(result["weights"])), 1e-14)
            self.assertIn("rules/atlas/sym/PI/square/", result["reproduce"]["command"])


if __name__ == "__main__":
    unittest.main()
