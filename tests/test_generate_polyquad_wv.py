"""Integration tests requiring the external C++ PyFR/Polyquad executable."""
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

from generate_polyquad_wv import DOMAINS, make_rule, search
from build_atlas import _check_rule_data
from rule_io import load_rule, write_rule

BINARY = os.environ.get("POLYQUAD_WV_BINARY", "polyquad")


@unittest.skipUnless(shutil.which(BINARY), "optional C++ Polyquad executable")
class TestPolyquadWV(unittest.TestCase):
    def test_reference_domains(self):
        for domain in DOMAINS:
            with self.subTest(domain=domain):
                # Search one-point degree-one centroid rules through the actual
                # upstream optimizer, then replay their captured compact orbit.
                orbit = next(search(BINARY, domain, 1, 1, 12345, 1, 1000, 1e-12))
                rule, margin = make_rule(BINARY, domain, 1, orbit, 12345)
                self.assertGreater(margin, 0)
                self.assertEqual(rule["points"], 1)
                self.assertEqual(rule["symmetry"], "full")
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / (rule["id"] + ".json")
                    write_rule(path, rule)
                    data = load_rule(path)
                    data["_path"] = ROOT / "rules" / "polyquad_wv" / domain / path.name
                    self.assertEqual(_check_rule_data(
                        "polyquad_wv", "PQWV", "PI", domain, data, path.name,
                        require_proof=False), [])
                    replay, _ = make_rule(BINARY, domain, 1, orbit, 12345)
                    self.assertEqual(replay, rule)


if __name__ == "__main__":
    unittest.main()
