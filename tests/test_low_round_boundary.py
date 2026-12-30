"""Small analytic boundary rules must satisfy every actual facet."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "code")]
from build_atlas import moment_residual
from boundary_check import is_boundary_collocated
from cone_collocated_low import rule as cone_rule
from cylinder_sbp_low import rule as cylinder_rule
from shell_boundary_layers import degree7


class LowRoundBoundaryTest(unittest.TestCase):
    def assert_rule(self, domain, degree, nodes, weights, count):
        X, W = np.array(nodes), np.array(weights)
        self.assertEqual(len(X), count)
        self.assertLess(moment_residual(domain, degree, X, W), 1e-13)
        self.assertTrue(is_boundary_collocated(domain, X, W, degree, "full"))

    def test_cone(self):
        for degree, count in [(1, 3), (2, 8), (3, 11)]:
            data = cone_rule(degree)
            self.assert_rule("cone", degree, data["nodes"], data["weights"], count)

    def test_cylinder(self):
        for degree, count in [(1, 4), (2, 13), (3, 13)]:
            self.assert_rule("cylinder", degree, *cylinder_rule(degree), count)

    def test_shell(self):
        self.assert_rule("shell", 7, *degree7(66), 66)


if __name__ == "__main__":
    unittest.main()
