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


if __name__ == "__main__":
    unittest.main()
