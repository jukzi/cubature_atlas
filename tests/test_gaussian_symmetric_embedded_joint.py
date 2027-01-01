"""Small analytic symmetric embedded Gaussian pairs fill the first gaps."""
from pathlib import Path
import tempfile
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))
from gaussian_symmetric_embedded_joint import search
from rule_io import load_rule
from embedding import validate
from symmetric_embedding import is_symmetric_embedded, subrules


class GaussianSymmetricEmbeddedJointTests(unittest.TestCase):
    def test_exact_low_degree_shared_orbit_pairs(self):
        for d, q, n, k in [(3,3,7,1),(3,5,15,7),(4,3,9,1),(4,5,25,9)]:
            with self.subTest(dimension=d, degree=q), tempfile.TemporaryDirectory() as path:
                out = Path(path)
                self.assertFalse(search(d,q,n-1,1,3301,out))
                self.assertTrue(search(d,q,n,1,3301,out))
                rule = load_rule(next(out.glob("*.json")))
                self.assertEqual(rule["points"], n)
                self.assertEqual(rule["embedding"]["points"], k)
                self.assertNotIn("extra_nodes", rule["embedding"])
                self.assertFalse(validate(rule))
                self.assertTrue(is_symmetric_embedded(rule))
                for sub in subrules(rule):
                    self.assertGreater(min(sub["weights"]), 0)
                    self.assertTrue(np.all(np.isfinite(sub["nodes"])))


if __name__ == "__main__":
    unittest.main()
