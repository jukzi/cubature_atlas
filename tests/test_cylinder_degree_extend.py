"""Small end-to-end regression for the cylinder degree-extension command."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from round_volume_warm import verify
from rule_io import dumps_rule, load_rule


class CylinderDegreeExtendTests(unittest.TestCase):
    def test_cli_extends_two_node_rule(self):
        # A central pair integrates every linear polynomial exactly.
        source = {
            "id": "test-cylinder-linear", "family": "minimal_pointcount_for_degree_n_PI",
            "domain": "cylinder", "dimension": 3, "degree": 1, "points": 2,
            "quality": "PI", "origin": "found", "status": "numerical",
            "nodes": [[.3, .2, .4], [-.3, -.2, -.4]], "weights": [math.pi, math.pi],
            "method": "Linear test pair.",
            "reproduce": {"script": "test.py", "seed": 17, "command": "python test.py"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            src = directory / "source.json"
            src.write_text(dumps_rule(source), encoding="utf-8")
            output = directory / "out"
            command = [
                sys.executable, str(ROOT / "code" / "cylinder_degree_extend.py"),
                "--source", str(src), "--degree", "2", "--points", "8",
                "--seed", "42", "--seconds", "8", "--out", str(output),
            ]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            path = output / "CA-Y3-02-8-PI-MPC.json"
            self.assertTrue(path.is_file(), result.stdout + result.stderr)
            rule = load_rule(path)
            self.assertEqual(rule["degree"], 2)
            self.assertEqual(rule["points"], 8)
            self.assertEqual(rule["quality"], "PI")
            self.assertEqual(rule["status"], "numerical")
            nodes = np.asarray(rule["nodes"], dtype=float)
            weights = np.asarray(rule["weights"], dtype=float)
            np.testing.assert_allclose(nodes[::2], -nodes[1::2], atol=1e-14)
            np.testing.assert_allclose(weights[::2], weights[1::2], atol=1e-14)
            ok, residual, margin = verify("cylinder", 2, nodes, weights)
            self.assertTrue(ok)
            self.assertLess(residual, 1e-12)
            self.assertGreater(margin, 0)
            self.assertTrue(rule["method"].endswith(source["method"]))
            self.assertEqual(rule["reproduce"]["seed"], 17)
            self.assertTrue(rule["reproduce"]["command"].startswith("python test.py && "))
            self.assertIn("--seed 42", rule["reproduce"]["command"])


if __name__ == "__main__":
    unittest.main()
