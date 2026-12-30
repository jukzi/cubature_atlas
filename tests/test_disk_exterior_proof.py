"""Regression tests for the far-exterior disk Krawczyk certificate."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import verify_disk as vd
import verify_rigorous as vr


# Easwaran, Fialkow, Petrovic (2006), Example 4.3; original decimal tokens.
# DOI: 10.1016/j.cam.2005.02.001. The first point's radius exceeds 6.5.
NODES = [
    ('6.55358190036050584215', '-0.45461134734919122880', '4.99787674016841903155E-7'),
    ('0.377460160853596079677', '-0.85047970099245546502', '0.17233042535635923651'),
    ('-0.63774728185466006389', '0.55375797790346956403', '0.30007237744857386176'),
    ('0.040536142246154038554', '0.86086515965431581674', '0.27140951482808930078'),
    ('0.73902762187825758550', '-0.23128713932410755117', '0.41368199712240079322'),
    ('-0.055037616622124389525', '-0.51789629817736177821', '0.49336826466067161535'),
    ('-0.77661172655481571874', '-0.15785899090034694779', '0.38666536428001292860'),
    ('-0.47092520388169095707', '-0.82402758522954932607', '0.15102457933153305051'),
    ('-0.0048344828295364545458', '0.20568997559253167978', '0.64347148861000654824'),
    ('0.68246584131955073295', '0.48801404100843079075', '0.30956814216447188665'),
]


class DiskExteriorProof(unittest.TestCase):
    def setUp(self):
        vd.bind(vr)
        self.x = [[Fraction(x), Fraction(y)] for x, y, _ in NODES]
        self.w = [Fraction(w) for _, _, w in NODES]

    def test_exact_published_exterior_rule(self):
        stored, exist = vd.check(6, self.x, self.w)
        self.assertTrue(stored["res_ok"])
        self.assertLess(stored["res_bound"], 1e-19)
        self.assertTrue(exist["proved"], exist)
        self.assertEqual(exist["quality_proved"], "PO")
        self.assertEqual(exist["mode"], "full")
        self.assertLess(exist["dist"], 1e-13)

    def test_perturbed_exterior_rule_is_not_accepted(self):
        # Even with a tiny weight, incorrect far exterior coordinates must
        # fail the unchanged exact residual threshold.
        self.x[0][0] += Fraction(1, 1000000)
        stored, _ = vd.check(6, self.x, self.w)
        self.assertFalse(stored["res_ok"])

    def test_exterior_derivative_bounds(self):
        # R = 7: exact rational upper bounds via Chebyshev and scaled
        # Markov--Kellogg, deliberately coarser than the sharp bounds.
        g, grad, hess = vd.disk_bounds(6, 7.)
        self.assertGreaterEqual(g, 14**6)
        self.assertGreaterEqual(grad, 36*14**6)
        self.assertGreaterEqual(hess, 36*25*14**6)


if __name__ == "__main__":
    unittest.main()
