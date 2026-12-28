"""Small end-to-end warm solver regression without a long search."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rule_io import unpack_rule


class WarmTriangleTest(unittest.TestCase):
    def test_degree_two_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            source = tmp / "source.json"
            source.write_text(json.dumps({
                "domain": "triangle",
                "degree": 2,
                "nodes": [[1/6, 1/6, 1/6], [1/6, 2/3, 1/6], [2/3, 1/6, 1/6]],
            }))
            subprocess.run(
                [sys.executable, str(ROOT / "code" / "triangle_warm_degree.py"),
                 "--source", str(source), "--degree", "2", "--out", str(tmp),
                 "--resume", str(tmp / "checkpoint.npz"), "--steps", "2"],
                check=True, timeout=30,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            result = unpack_rule(json.loads((tmp / "CA-T2-02-3-PI-MPC.json").read_text()))
            self.assertEqual(result["points"], 3)
            self.assertLess(result["residual_reported"], 1e-14)
            self.assertTrue(np.all(np.asarray(result["weights"]) > 0))


if __name__ == "__main__":
    unittest.main()
