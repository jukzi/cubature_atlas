"""Integration smoke tests for the optional upstream Polyquad package."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))
import generate_polyquad
import build_atlas
from rule_io import load_rule


@unittest.skipUnless(importlib.util.find_spec("polyquad"), "optional polyquad dependency")
class TestPolyquad(unittest.TestCase):
    def test_reference_domains(self):
        for domain in ("triangle", "square", "tetra", "cube", "pyramid"):
            for degree in (1, 2):
                with self.subTest(domain=domain, degree=degree):
                    rule, residual = generate_polyquad.generate(domain, degree, 1e-11)
                    self.assertLess(residual, 1e-11)
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / (rule["id"] + ".json")
                        generate_polyquad.write_rule(path, rule)
                        # Atlas validation expects a repository-relative path.
                        data = load_rule(path)
                        data["_path"] = ROOT / "rules" / "polyquad" / domain / path.name
                        self.assertEqual(build_atlas._check_rule_data(
                            "polyquad", "PQ", None, domain, data, path.name,
                            require_proof=False), [])


    def test_legendre_qr_variant(self):
        from verify_rigorous import stored_check
        from fractions import Fraction

        for domain in ("triangle", "square"):
            rule, _ = generate_polyquad.generate(domain, 47, 1e-11, legendre_qr=True)
            self.assertIn("not upstream monomial QR", rule["method"])
            x = [[Fraction(str(v)) for v in node] for node in rule["nodes"]]
            w = [Fraction(str(v)) for v in rule["weights"]]
            self.assertTrue(stored_check(domain, 47, x, w)["res_ok"])

    def test_positive_triangle_rotation(self):
        rule, residual = generate_polyquad.generate("triangle", 2, 1e-11, rotate_degrees=60)
        self.assertEqual(rule["quality"], "PO")
        self.assertEqual(rule["points"], 6)
        self.assertTrue(all(w > 0 for w in rule["weights"]))
        self.assertLess(residual, 1e-11)
        self.assertIn("--rotate-degrees 60", rule["reproduce"]["command"])

    def test_legendre_refinement(self):
        from fractions import Fraction
        from verify_rigorous import stored_check

        for domain in ("triangle", "square"):
            with self.subTest(domain=domain):
                rule, residual = generate_polyquad.generate(domain, 20, 1e-11, polish_legendre=True)
                self.assertLess(residual, 1e-11)
                self.assertIn("--polish-legendre", rule["reproduce"]["command"])
                x = [[Fraction(str(v)) for v in node] for node in rule["nodes"]]
                w = [Fraction(str(v)) for v in rule["weights"]]
                self.assertTrue(stored_check(domain, 20, x, w)["res_ok"])


class TestPyramidLegendreMoments(unittest.TestCase):
    def test_dense_memory_guard(self):
        with self.assertRaises(MemoryError):
            generate_polyquad.legendre_grid_nodes("cube", 100, 3072)

    def test_shifted_moments(self):
        from fractions import Fraction

        integral = generate_polyquad.pyramid_shifted_integral
        self.assertEqual(integral(0, 0, 0), Fraction(4, 3))
        self.assertEqual(integral(0, 0, 1), Fraction(-2, 3))
        self.assertEqual(integral(1, 0, 0), 0)


if __name__ == "__main__":
    unittest.main()
