import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))

import numpy as np

import build_atlas
import shell_proof
import import_shell_mustard as mustard


class ShellTest(unittest.TestCase):
    def test_volume_and_moments(self):
        self.assertAlmostEqual(build_atlas.VOL["shell"], 7 * np.pi / 6)
        exps, vals = build_atlas.monomials("shell", 2)
        val = {tuple(int(c) for c in e): v for e, v in zip(exps, vals)}
        self.assertAlmostEqual(val[(0, 0, 0)], 7 * np.pi / 6)
        # integral of x^2 over the shell: 4 pi / 3 * (1 - R^5) / 5
        self.assertAlmostEqual(val[(2, 0, 0)], 4 * np.pi / 3 * (1 - 0.5 ** 5) / 5)

    def test_margin(self):
        self.assertAlmostEqual(build_atlas.margin("shell", np.array([[0.75, 0, 0]])), 0.25)
        self.assertLess(build_atlas.margin("shell", np.array([[0.4, 0, 0]])), 0)

    def test_mustard_rules_are_proved(self):
        for m in (0, 1):
            degree, X, W = mustard.rule(m)
            Xq = [[__import__("fractions").Fraction(float(c)) for c in p] for p in X]
            Wq = [__import__("fractions").Fraction(float(w)) for w in W]
            stored, exist = shell_proof.check(degree, Xq, Wq)
            self.assertTrue(exist["proved"], exist)
            self.assertTrue(stored["res_ok"])
            X[0][2] *= 1 + 1e-6
            Xq = [[__import__("fractions").Fraction(float(c)) for c in p] for p in X]
            self.assertFalse(shell_proof.check(degree, Xq, Wq)[1]["proved"])


if __name__ == "__main__":
    unittest.main()
