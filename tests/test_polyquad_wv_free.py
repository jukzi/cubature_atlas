# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-basis, independent-node solver and Atlas adapter integration checks."""

import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

HAS_NUMBA = importlib.util.find_spec("numba") is not None
if HAS_NUMBA:
    import polyquad_wv_free as f
    from generate_polyquad_wv_free import (
        FAMILY,
        make_rule,
        to_reference,
        from_reference,
        chain_replay,
    )
    from rule_io import load_rule
    from build_atlas import _check_rule_data


@unittest.skipUnless(HAS_NUMBA, "optional Numba compiled solver")
class TestWVFree(unittest.TestCase):
    def test_full_basis_and_independent_derivatives(self):
        import math

        for shape, (code, dim, vol) in f.SHAPES.items():
            with self.subTest(shape=shape):
                x = np.zeros((2, dim))
                if shape in ("tri", "tet"):
                    x[:] = -0.6
                if shape == "pyr":
                    x[:, 2] = -0.4
                A, G = f.free_matrix(shape, 5, x, True)
                self.assertEqual(A.shape, (math.comb(5 + dim, dim), 2))
                self.assertEqual(G.shape, (len(A), 2 * dim))
                for j in range(x.size):
                    h = 1e-6
                    u, v = x.copy(), x.copy()
                    u.ravel()[j] += h
                    v.ravel()[j] -= h
                    dif = (
                        f.free_matrix(shape, 5, u, False)[0]
                        - f.free_matrix(shape, 5, v, False)[0]
                    ) / (2 * h)
                    expected = np.zeros_like(A)
                    expected[:, j // dim] = G[:, j]
                    np.testing.assert_allclose(dif, expected, rtol=1e-5, atol=1e-7)

    def test_free_nonlinear_refinement(self):
        start = np.array([[-0.7, -0.7], [0.3, -0.6], [-0.6, 0.3]])
        y, n, status, residual = f.minimise("tri", 2, start, budget=200)
        self.assertGreaterEqual(status, 0)
        self.assertLess(residual, 1e-10)
        w, res = f.weights("tri", 2, y)
        self.assertGreater(w.min(), 0)
        self.assertLess(res, 1e-10)
        x, weights, margin = from_reference("triangle", y, w)
        self.assertGreater(margin, 0)
        self.assertAlmostEqual(weights.sum(), 0.5)

    def test_vector_hinges_and_replay_comment(self):
        points = np.array([-0.8, -0.8, 0.2, -0.5, -0.8, 0.2])
        scalar, _ = f._penalty_free(0, 2, points, 1e-9)
        vector, _ = f._penalty_vector(0, 2, points, 1e-9)
        self.assertAlmostEqual(scalar**2, float(vector @ vector))
        start = np.array([[-0.7, -0.7], [0.3, -0.6], [-0.6, 0.3]])
        y, _, status, residual = f.minimise(
            "tri", 2, start, budget=200, vector_penalty=True
        )
        self.assertGreaterEqual(status, 0)
        self.assertLess(residual, 1e-10)
        previous = "printf parent # trailing comment"
        command = chain_replay(previous, "printf replay")
        self.assertTrue(command.startswith(previous + "\n"))
        self.assertIn("\n[ $? -eq 0 ] && ", command)
        if shutil.which("sh"):
            proc = subprocess.run(
                ["sh", "-c", command], capture_output=True, text=True, check=True
            )
            self.assertEqual(proc.stdout, "parentreplay")

    def test_rank_deficiency_is_reported(self):
        start = np.full((3, 2), -0.5)
        _, _, status, _ = f.minimise("tri", 2, start, budget=20)
        self.assertLess(status, 0)

    def test_exporter_replay_and_new_candidate(self):
        points = [[-2 / 3, -2 / 3], [1 / 3, -2 / 3], [-2 / 3, 1 / 3]]
        w, residual = f.weights("tri", 2, np.array(points))
        result = {"points": points, "weights": w.tolist(), "seed": 12345}
        rule, margin, l2 = make_rule("triangle", 2, 3, result)
        self.assertGreater(margin, 0)
        self.assertEqual(rule["family"], FAMILY)
        self.assertEqual(rule["quality"], "PI")
        self.assertEqual(rule["points"], 3)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rules"
            cmd = [
                sys.executable,
                str(ROOT / "code" / "generate_polyquad_wv_free.py"),
                "triangle",
                "2",
                "3",
                "--seed",
                "12345",
                "--replay",
                json.dumps(points),
                "--out",
                str(out),
            ]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            proc = subprocess.run(
                cmd, cwd=tmp, env=env, text=True, capture_output=True, timeout=180
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            path = out / (rule["id"] + ".json")
            self.assertTrue(path.is_file())
            data = load_rule(path)
            data["_path"] = ROOT / "rules" / FAMILY / "triangle" / path.name
            self.assertEqual(
                _check_rule_data(
                    FAMILY,
                    "MPC",
                    "PI",
                    "triangle",
                    data,
                    path.name,
                    require_proof=False,
                ),
                [],
            )
            self.assertEqual(data["reproduce"]["seed"], 12345)
            expected, expected_weights, _ = from_reference(
                "triangle", np.array(points), w
            )
            np.testing.assert_array_equal(data["nodes"], expected)
            np.testing.assert_array_equal(data["weights"], expected_weights)

    def test_tsqr_full_frame_dense_equivalence(self):
        rng = np.random.default_rng(42)
        for shape, (_, dim, _) in f.SHAPES.items():
            x = rng.uniform(-0.9, -0.71, (5, dim))
            wd, rd = f.weights(shape, 4, x)
            for block in (3, 8):
                wt, rt = f.weights_tsqr(shape, 4, x, block)
                np.testing.assert_allclose(wt, wd, rtol=1e-10, atol=1e-10)
                self.assertAlmostEqual(rt, rd, places=10)

    def test_tsqr_rank_deficiency(self):
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            f.weights_tsqr("tri", 2, np.full((3, 2), -0.5), 2)

    def test_exporter_tsqr_replay_deterministic(self):
        points = [[-2 / 3, -2 / 3], [1 / 3, -2 / 3], [-2 / 3, 1 / 3]]
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            base = [
                sys.executable,
                str(ROOT / "code/generate_polyquad_wv_free.py"),
                "triangle",
                "2",
                "3",
                "--seed",
                "4321",
                "--weight-solver",
                "tsqr",
                "--row-block",
                "2",
                "--replay",
                json.dumps(points),
            ]
            rules = []
            for j in range(2):
                out = Path(tmp) / str(j)
                subprocess.run(
                    base + ["--out", str(out)],
                    cwd=tmp,
                    env=env,
                    check=True,
                    timeout=180,
                )
                rules.append(load_rule(out / "CA-T2-02-3-PI-MPC.json"))
            for key in ("nodes", "weights"):
                np.testing.assert_array_equal(rules[0][key], rules[1][key])
            command = rules[0]["reproduce"]["command"]
            self.assertIn("--weight-solver tsqr --row-block 2", command)


    def test_exact_orbits_subgroups_and_invalid_input(self):
        # Full octahedral group, nontrivial proper subgroup, and trivial group.
        x = np.array([[0.2, 0.3, 0.4], [-0.2, 0.3, 0.4]])
        ids, ops = f.exact_orbits(x)
        self.assertEqual(len(ops), 2)
        np.testing.assert_array_equal(ids, [0, 0])
        w, r = f.weights_exact_orbit("hex", 2, x, 2)
        wd, rd = f.weights("hex", 2, x)
        np.testing.assert_allclose(w, wd, rtol=0, atol=1e-14)
        self.assertAlmostEqual(r, rd)
        x[0, 0] = np.nextafter(x[0, 0], np.inf)
        with self.assertRaisesRegex(ValueError, "No nontrivial"):
            f.weights_exact_orbit("hex", 2, x)
        duplicate = np.array([[0., 0.3, 0.4], [-0., 0.3, 0.4]])
        for invalid in [duplicate, np.empty((0, 3)), np.zeros(3),
                        np.array([[np.nan, 0., 0.]]), np.array([[np.inf, 0., 0.]])]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    f.weights_exact_orbit("hex", 2, invalid)
        with self.assertRaises(ValueError):
            f.weights_exact_orbit("quad", 2, np.array([[0., 0.]]))
        # Two nearly indistinguishable independent orbit columns.
        tau = np.nextafter(0.5, 1.)
        near = np.array([[0.5, .3, .4], [-.5, .3, .4],
                         [tau, .3, .4], [-tau, .3, .4]])
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            f.weights_exact_orbit("hex", 3, near)

    def test_exact_orbit_uses_all_moment_rows_twice(self):
        import math
        from unittest.mock import patch

        original = f.weight_blocks
        counts = []

        def traced(*args, **kwargs):
            count = 0
            for A, b in original(*args, **kwargs):
                count += len(b)
                yield A, b
            counts.append(count)

        x = np.array([[0.2, 0.3, 0.4], [-0.2, 0.3, 0.4]])
        with patch.object(f, "weight_blocks", traced):
            f.weights_exact_orbit("hex", 3, x, 4)
        self.assertEqual(counts, [math.comb(6, 3)] * 2)

    def test_exact_orbit_replay_and_refusal(self):
        import itertools
        a=1/np.sqrt(3)
        x=np.array(list(itertools.product((-a,a),repeat=3)))
        o,g=f.exact_orbits(x)
        self.assertEqual(len(g),48)
        self.assertEqual(len(np.unique(o)),1)
        w,r=f.weights_exact_orbit("hex",3,x,4)
        wd,rd=f.weights("hex",3,x)
        wt,rt=f.weights_tsqr("hex",3,x,8)
        np.testing.assert_allclose(w,wd,rtol=0,atol=1e-14)
        np.testing.assert_allclose(w,wt,rtol=0,atol=1e-14)
        self.assertLess(r,1e-13)
        y=x.copy(); y[0,0]=np.nextafter(y[0,0],np.inf)
        o,g=f.exact_orbits(y)
        self.assertLess(len(g),48)
        self.assertEqual(np.sum(o==o[0]),1)
        z=np.random.default_rng(42).uniform(-.9,.9,(9,3))
        with self.assertRaises(ValueError): f.weights_exact_orbit("hex",3,z)
        with tempfile.TemporaryDirectory() as tmp:
            env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            base=[sys.executable,str(ROOT/"code/generate_polyquad_wv_free.py"),"cube","3","8","--seed","631","--weight-solver","orbit","--row-block","4","--replay",json.dumps(x.tolist())]
            rules=[]
            for i in range(2):
                out=Path(tmp)/str(i)
                subprocess.run(base+["--out",str(out)],cwd=tmp,env=env,check=True,timeout=180)
                rules.append(load_rule(out/"CA-C3-03-8-PI-MPC.json"))
            for key in ("nodes","weights"):
                np.testing.assert_array_equal(rules[0][key],rules[1][key])
            self.assertIn("--weight-solver orbit --row-block 4",rules[0]["reproduce"]["command"])

if __name__ == "__main__":
    unittest.main()
