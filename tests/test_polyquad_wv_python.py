# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the standalone GPL Witherden–Vincent Python adaptation."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import polyquad_wv_python as solver
from generate_polyquad_wv_python import DOMAINS, FAMILY, TAG, expand_orbits, make_rule
from build_atlas import _check_rule_data
from rule_io import load_rule, write_rule

CENTROIDS = {
    "triangle": "1 0 0",
    "square": "1 0 0 0",
    "tetra": "1 0 0 0 0",
    "cube": "1 0 0 0 0 0 0",
    "pyramid": "1 0 0 0\n-0.5",
}


class TestPolyquadWVPython(unittest.TestCase):
    def test_reference_domains_and_exact_replay(self):
        for domain in DOMAINS:
            with self.subTest(domain=domain):
                orbit = CENTROIDS[domain]
                rows = list(expand_orbits(domain, 1, [orbit, orbit], "numpy"))
                self.assertEqual(len(rows), 2)
                rule, margin = make_rule(domain, 1, orbit, 12345, "numpy", rows[0])
                replay, _ = make_rule(domain, 1, orbit, 12345, "numpy", rows[1])
                self.assertEqual(rule, replay)
                self.assertEqual(rule["family"], FAMILY)
                self.assertEqual(rule["quality"], "PI")
                self.assertEqual(rule["points"], 1)
                self.assertEqual(rule["symmetry"], "full")
                self.assertGreater(margin, 0)
                self.assertEqual(rule["reproduce"]["seed"], 12345)
                self.assertIn("--mode numpy", rule["reproduce"]["command"])
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / (rule["id"] + ".json")
                    write_rule(path, rule)
                    data = load_rule(path)
                    data["_path"] = ROOT / "rules" / FAMILY / domain / path.name
                    self.assertEqual(
                        _check_rule_data(
                            FAMILY,
                            TAG,
                            "PI",
                            domain,
                            data,
                            path.name,
                            require_proof=False,
                        ),
                        [],
                    )

    def test_pure_numpy_refinement(self):
        d = solver.Domain("tri", 2, (0, 1, 0), True)
        result = d.minimise(np.array([0.2]))
        self.assertLess(result.residual, 1e-10)
        self.assertGreater(result.weights.min(), 0)

    @unittest.skipUnless(solver.HAS_NUMBA, "optional Numba acceleration")
    def test_analytic_matrix_and_derivatives(self):
        rng = np.random.default_rng(42)
        for shape in solver.SHAPES:
            with self.subTest(shape=shape):
                counts = tuple([1] * len(solver.SHAPES[shape][0]))
                d = solver.Domain(shape, 12, counts)
                x = d.canonical(d.seed(rng))
                A, G = solver.orbit_matrix(shape, d.q, counts, x, True)
                B = solver.basis_jit(shape, d.q, d.expand(x), groups=d.orbit_sizes)
                np.testing.assert_allclose(A, B, rtol=1e-10, atol=1e-10)
                for j in range(len(x)):
                    y, z = x.copy(), x.copy()
                    h = 1e-6
                    y[j] += h
                    z[j] -= h
                    fd = (
                        solver.orbit_matrix(shape, d.q, counts, y)[0]
                        - solver.orbit_matrix(shape, d.q, counts, z)[0]
                    ) / (2 * h)
                    wanted = np.zeros_like(A)
                    wanted[:, d.arg_orbits[j]] = G[:, j]
                    np.testing.assert_allclose(fd, wanted, rtol=2e-5, atol=2e-6)
                eq, _ = solver.penalty_gradient(shape, counts, x)
                self.assertAlmostEqual(eq, np.linalg.norm(x - d.clamp(x)))

    @unittest.skipUnless(solver.HAS_NUMBA, "optional Numba acceleration")
    def test_compiled_refinement_and_rank_fallback(self):
        for shape, counts, degree in [
            ("tri", (0, 1, 0), 2),
            ("quad", (0, 0, 1, 0), 3),
        ]:
            with self.subTest(shape=shape):
                d = solver.Domain(shape, degree, counts, True)
                d.jit = d.fast_jac = d.analytic = d.native_lm = True
                result = d.minimise(np.full(d.ndof, 0.2))
                self.assertLess(result.residual, 1e-10)
                self.assertGreater(result.weights.min(), 0)
        d = solver.Domain("tri", 4, (0, 2, 0), True)
        x = np.full(d.ndof, 0.2)
        _, _, status, _ = solver.minimise_native(d, x, 500)
        self.assertLess(status, 0)
        d.jit = d.fast_jac = d.analytic = d.native_lm = True
        result = d.minimise(x, 500)
        self.assertTrue(np.isfinite(result.weights).all())
        self.assertTrue(np.isfinite(result.residual))

    @unittest.skipUnless(solver.HAS_NUMBA, "optional Numba acceleration")
    def test_cli_optimized_export(self):
        # Warm JIT caches may be absent on CI. Do not compare solve wall time.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rules"
            cmd = [
                sys.executable,
                str(ROOT / "code" / "generate_polyquad_wv_python.py"),
                "triangle",
                "2",
                "3",
                "--seconds",
                ".2",
                "--seed",
                "12345",
                "--mode",
                "optimized",
                "--out",
                str(out),
            ]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            proc = subprocess.run(
                cmd,
                cwd=tmp,
                env=env,
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            files = list(out.glob("*.json"))
            self.assertEqual(len(files), 1)
            rule = load_rule(files[0])
            self.assertEqual(rule["family"], FAMILY)
            self.assertEqual(rule["quality"], "PI")
            self.assertEqual(rule["points"], 3)
            rule["_path"] = ROOT / "rules" / FAMILY / "triangle" / files[0].name
            self.assertEqual(
                _check_rule_data(
                    FAMILY,
                    TAG,
                    "PI",
                    "triangle",
                    rule,
                    files[0].name,
                    require_proof=False,
                ),
                [],
            )


if __name__ == "__main__":
    unittest.main()
