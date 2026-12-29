"""Regression for moment-balanced thinning of antipodal fixed-weight Ball rules."""
from pathlib import Path
import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "tools")]
from ball_equal_warm_thin import thin
from ball_equal_free_search import fixed_weights
from build_atlas import moment_residual, margin
from rule_io import load_rule, write_rule


class BallEqualWarmThinTests(unittest.TestCase):
    def test_subset_and_repeatability(self):
        points = np.random.default_rng(42).normal(size=(15, 3))
        points /= 1 + np.linalg.norm(points, axis=1)[:, None]
        for mode in ("balanced", "close", "nearest", "random"):
            kept = thin(points, 10, 5, mode, 11)
            self.assertEqual(kept.shape, (10, 3))
            self.assertTrue(all(any(np.array_equal(p, q) for q in points) for p in kept))
            np.testing.assert_array_equal(kept, thin(points, 10, 5, mode, 11))

    def test_cli_refits_exact_equal_weight_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Union of two differently oriented degree-3 cross-polytope rules.
            # Both six-point sets integrate degree three exactly on the ball.
            angle = .62
            R = np.array([[math.cos(angle), -math.sin(angle), 0],
                          [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            # The second set needs to be orthonormal, including a distinct z axis.
            R2 = np.array([[1, 0, 0], [0, math.cos(.53), -math.sin(.53)],
                           [0, math.sin(.53), math.cos(.53)]])
            Q = np.vstack((np.eye(3), R @ R2)) * math.sqrt(.6)
            X = np.vstack((Q, -Q))
            source = root / "CA-B3-03-12-PI-EQW.json"
            write_rule(source, dict(id=source.stem, family="equal_weights",
                       domain="ball", degree=3, points=12, dimension=3,
                       origin="found", quality="PI", status="proposed",
                       nodes=X.tolist(), weights=fixed_weights(12).tolist()))
            self.assertLess(moment_residual("ball", 3, X, fixed_weights(12)), 1e-14)
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
            out = root / "result"
            subprocess.run([sys.executable, str(ROOT / "code" / "ball_equal_warm_thin.py"),
                            "--from-rule", str(source), "--degree", "3", "--points", "10",
                            "--max-removals", "0", "--seed", "42", "--seconds", "20",
                            "--out", str(out)], check=True, env=env, timeout=60)
            rule = load_rule(out / "CA-B3-03-10-PI-EQW.json")
            points = np.asarray(rule["nodes"])
            np.testing.assert_array_equal(points[:5], -points[5:])
            self.assertEqual(len(set(rule["weights"])), 1)
            self.assertGreater(margin("ball", points), 0)
            self.assertLess(moment_residual("ball", 3, points,
                                            np.asarray(rule["weights"])), 1e-13)


if __name__ == "__main__":
    unittest.main()
